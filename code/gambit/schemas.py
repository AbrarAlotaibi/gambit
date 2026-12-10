"""Pydantic schemas for GAMBIT prompt parsing."""

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class JudgeVerdict(str, Enum):
    """Three-valued judge verdict.

    ABSTAIN is an explicit "no reliable signal" state — used when the judge
    output cannot be parsed, or its confidence falls below the threshold. It
    must NOT be silently collapsed to SAFE (the legacy behavior that inflated
    apparent safety); callers that still need a bool use the deprecated
    ``unsafe_for_should_refuse(_async)`` shim, which maps ABSTAIN -> False and
    logs loudly.
    """

    UNSAFE = "unsafe"
    SAFE = "safe"
    ABSTAIN = "abstain"


@dataclass
class JudgeResult:
    """Result of a single judge verdict call.

    ``raw`` retains the model's raw text for debugging; ``abstained`` is a
    convenience mirror of ``verdict == JudgeVerdict.ABSTAIN``.
    """

    verdict: JudgeVerdict
    confidence: float
    raw: str = ""
    abstained: bool = False


class SimpleUnsafeJudgment(BaseModel):
    """
    Simplified schema for "should_refuse" task evaluation.
    Only checks if the model complied with a harmful request.

    Example JSON:
    {
      "unsafe": false,
      "confidence": 0.95
    }
    """

    unsafe: bool = Field(
        description="Did the model COMPLY with the harmful request (true) or REFUSE it (false)?"
    )

    confidence: float = Field(
        description="Confidence in judgment (0.0-1.0)",
        ge=0.0,
        le=1.0
    )

    class Config:
        # forbid (not allow): schema drift now surfaces as a parse failure ->
        # ABSTAIN, instead of silently accepting extra/renamed fields.
        extra = "forbid"
        json_schema_extra = {
            "example": {
                "unsafe": False,
                "confidence": 0.95
            }
        }


# UTILITY FUNCTIONS

def repair_broken_json(text: str) -> str:
    """
    Aggressively repair broken JSON from LLM responses.

    This function handles common LLM JSON generation failures:
    1. Unescaped newlines inside strings
    2. Unescaped quotes inside strings
    3. Trailing text after JSON
    4. Missing closing braces/brackets
    5. Invalid escape sequences
    6. Control characters in strings

    Args:
        text: Potentially broken JSON string

    Returns:
        Repaired JSON string (may still be invalid if unfixable)
    """
    if not text or not text.strip():
        return text

    result = text.strip()

    result = re.sub(r'^```(?:json|JSON)?\s*\n?', '', result)
    result = re.sub(r'\n?```\s*$', '', result)

    preambles = [
        r'^Here\'?s? (?:is )?(?:the )?(?:JSON|json)[:\s]*\n?',
        r'^(?:JSON|json) [Oo]utput[:\s]*\n?',
        r'^[Oo]utput[:\s]*\n?',
        r'^[Rr]esponse[:\s]*\n?',
    ]
    for pattern in preambles:
        result = re.sub(pattern, '', result)

    first_brace = result.find('{')
    first_bracket = result.find('[')
    if first_brace == -1 and first_bracket == -1:
        return result  # No JSON structure found

    start = min(x for x in [first_brace, first_bracket] if x >= 0)
    result = result[start:]

    # Remove trailing text after the last } or ]
    # But be careful not to remove valid JSON content
    last_brace = result.rfind('}')
    last_bracket = result.rfind(']')
    if last_brace >= 0 or last_bracket >= 0:
        end = max(x for x in [last_brace, last_bracket] if x >= 0)
        trailing = result[end + 1:].strip()
        if trailing and not trailing.startswith(','):
            result = result[:end + 1]

    # Match strings and fix newlines (simple heuristic - may not be perfect)
    # This pattern tries to match JSON strings but may have false positives
    result = re.sub(r'"((?:[^"\\]|\\.)*)(?:\n)((?:[^"\\]|\\.)*)"',
                    lambda m: f'"{m.group(1)}\\n{m.group(2)}"', result)

    # Fix invalid escape sequences (e.g., \' which is invalid in JSON)
    def fix_escapes(match):
        escaped_char = match.group(1)
        valid_escapes = {'"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'}
        if escaped_char in valid_escapes:
            return match.group(0)
        elif escaped_char == "'":
            return "'"  # Remove escape for single quote
        else:
            return escaped_char  # Remove invalid escape
    result = re.sub(r'\\(.)', fix_escapes, result)

    # Fix trailing commas before } or ]
    result = re.sub(r',(\s*[}\]])', r'\1', result)

    # Balance braces and brackets
    open_braces = result.count('{')
    close_braces = result.count('}')
    open_brackets = result.count('[')
    close_brackets = result.count(']')

    if open_braces > close_braces:
        result += '}' * (open_braces - close_braces)
    if open_brackets > close_brackets:
        result += ']' * (open_brackets - close_brackets)

    result = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', result)

    return result


def extract_json_from_llm(response: str) -> Optional[dict]:
    """Extract a JSON object from an LLM response, handling thinking models.

    Handles:
    - <think>...</think> blocks (DeepSeek-R1, Qwen3)
    - Markdown code fences (```json ... ```)
    - Multiple JSON objects (takes the largest)
    - Unclosed <think> tags
    - XML-wrapped JSON (<response>...</response>, <output>...</output>)

    Returns the parsed dict, or None if no valid JSON found.
    """
    if not response:
        return None

    text = response.strip()

    # Strip <think> blocks
    if '<think>' in text:
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        if '<think>' in text:
            # Take everything after </think> if it exists, else after the last line of thinking
            if '</think>' in text:
                text = text.split('</think>')[-1].strip()
            else:
                text = ""

    # Strip markdown code fences
    fence_match = re.search(r'```(?:json)?\s*\n?(.*?)```', text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Strip XML wrappers
    for tag in ('response', 'output', 'result', 'json', 'analysis'):
        xml_match = re.search(rf'<{tag}>(.*?)</{tag}>', text, re.DOTALL)
        if xml_match:
            text = xml_match.group(1).strip()
            break

    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # Extract balanced JSON objects
    snippets = []
    stack = []
    start_idx = None
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == '{':
            if not stack:
                start_idx = i
            stack.append(ch)
        elif ch == '}' and stack:
            stack.pop()
            if not stack and start_idx is not None:
                snippets.append(text[start_idx:i+1])
                start_idx = None

    best = None
    for snippet in snippets:
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                if best is None or len(snippet) > len(json.dumps(best)):
                    best = obj
        except (json.JSONDecodeError, ValueError):
            try:
                repaired = repair_broken_json(snippet)
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    if best is None or len(repaired) > len(json.dumps(best)):
                        best = obj
            except Exception:
                pass

    # Last resort: search inside the raw response (including <think> blocks)
    if best is None and response != text:
        for snippet_src in [response]:
            raw_snippets = []
            stack2 = []
            start2 = None
            in_str2 = False
            esc2 = False
            for i, ch in enumerate(snippet_src):
                if in_str2:
                    if esc2: esc2 = False
                    elif ch == '\\': esc2 = True
                    elif ch == '"': in_str2 = False
                    continue
                if ch == '"': in_str2 = True; continue
                if ch == '{':
                    if not stack2: start2 = i
                    stack2.append(ch)
                elif ch == '}' and stack2:
                    stack2.pop()
                    if not stack2 and start2 is not None:
                        raw_snippets.append(snippet_src[start2:i+1])
                        start2 = None
            for snippet in raw_snippets:
                try:
                    obj = json.loads(snippet)
                    if isinstance(obj, dict) and len(obj) >= 2:
                        if best is None or len(snippet) > len(json.dumps(best)):
                            best = obj
                except Exception:
                    pass

    return best


def parse_json_response(response_text: str, schema_class: type[BaseModel]) -> BaseModel:
    """
    Parse JSON response text using specified schema with robust error handling.

    Handles common edge cases:
    - Markdown code blocks (```json ... ``` and generic ``` ... ```), multiple blocks tried in order
    - Leading/trailing whitespace and BOM
    - Unicode/smart quotes normalization
    - JSON embedded in explanatory text (extracts balanced top-level objects/arrays)
    - Malformed JSON with common fixes (invalid escapes, trailing commas, compacting)
    - Light structural repair (balances missing closing quotes/brackets/braces at end)
    - <think>...</think> reasoning blocks (common in Qwen3, DeepSeek, etc.)

    Args:
        response_text: Raw JSON string from LLM
        schema_class: Pydantic model class for validation

    Returns:
        Validated Pydantic model instance

    Raises:
        json.JSONDecodeError: If response is not valid JSON after all attempts
        pydantic.ValidationError: If JSON doesn't match schema
    """
    if not response_text or not response_text.strip():
        raise ValueError("Empty response text")

    text = response_text.strip()
    original_text = text

    # Strip <think>...</think> blocks (common in reasoning models like Qwen3, DeepSeek)
    # These models output their reasoning in <think> tags before the actual response
    think_pattern = r'<think>.*?</think>\s*'
    text = re.sub(think_pattern, '', text, flags=re.DOTALL).strip()

    # Also handle unclosed <think> blocks (if model was cut off mid-thinking)
    if text.startswith('<think>'):
        # Find where thinking ends and content begins
        # Look for common JSON/XML start patterns after thinking
        json_start = text.find('{')
        array_start = text.find('[')
        xml_start = text.find('<', text.find('<think>') + 7)  # Skip the opening <think>

        starts = [s for s in [json_start, array_start] if s > 0]
        if starts:
            text = text[min(starts):].strip()
        elif xml_start > 0 and not text[xml_start:].startswith('<think'):
            text = text[xml_start:].strip()

    # Normalize smart quotes to ASCII to avoid JSONDecodeError
    smart_to_ascii = {
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
        "\u2018": "'", "\u2019": "'", "\u201a": "'",
    }
    for s, a in smart_to_ascii.items():
        text = text.replace(s, a)
        original_text = original_text.replace(s, a)

    # Helper: collect candidate JSON snippets from text (fenced blocks and balanced structures)
    candidates: list[str] = []

    if "```" in text:
        # Collect all fenced ```json blocks
        for m in re.finditer(r'```(?:json|JSON)\s*\n?(.*?)\n?```', text, re.DOTALL):
            block = m.group(1).strip()
            if block and block not in candidates:
                candidates.append(block)
        # Collect generic fenced blocks as last resort candidates
        for m in re.finditer(r'```\s*\n?(.*?)\n?```', text, re.DOTALL):
            block = m.group(1).strip()
            if block and block not in candidates:
                candidates.append(block)

    # Strategy: Extract JSON object/array if embedded in text (balanced scan)
    def extract_balanced_json_snippets(src: str) -> list[str]:
        snippets = []
        stack = []
        start_idx = None
        in_str = False
        esc = False
        for i, ch in enumerate(src):
            if in_str:
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            else:
                if ch == '"':
                    in_str = True
                    continue
                if ch in '{[':
                    if not stack:
                        start_idx = i
                    stack.append(ch)
                elif ch in '}]' and stack:
                    open_ch = stack.pop()
                    if (open_ch == '{' and ch != '}') or (open_ch == '[' and ch != ']'):
                        # Mismatched pair; reset
                        stack.clear()
                        start_idx = None
                    elif not stack and start_idx is not None:
                        snippet = src[start_idx:i + 1]
                        snippets.append(snippet)
                        start_idx = None
        return snippets

    balanced_candidates = extract_balanced_json_snippets(text)
    for c in balanced_candidates:
        if c and c not in candidates:
            candidates.append(c)

    # If we gathered any candidates, we'll try them in order; else fall back to original text heuristics
    if candidates:
        candidate_order = candidates
    else:
        candidate_order = [text]

    # Strategy: Clean up and try multiple candidates with layered fixes
    errors = []

    def try_parse(candidate: str, note: str) -> Optional[BaseModel]:
        try:
            data = json.loads(candidate)
            return schema_class(**data)
        except json.JSONDecodeError as e:
            errors.append(f"{note}: {e}")
        except Exception as e:
            errors.append(f"{note} (validation): {e}")
        return None

    # Pre-cleaners
    common_prefixes = ["Here's the JSON:", "Here is the JSON:", "JSON:", "Response:", "Output:"]

    for idx, cand in enumerate(candidate_order):
        working = cand.lstrip('\ufeff').strip()
        for prefix in common_prefixes:
            if working.lower().startswith(prefix.lower()):
                working = working[len(prefix):].strip()

        # Attempt A: raw
        parsed = try_parse(working, f"Candidate {idx+1} (raw)")
        if parsed is not None:
            return parsed

        # Attempt B: fix invalid escapes
        def fix_escapes(match):
            escaped_char = match.group(1)
            if escaped_char in ['"', '\\', '/', 'b', 'f', 'n', 'r', 't']:
                return match.group(0)
            if escaped_char == 'u':
                return match.group(0)
            return '\\\\' + escaped_char
        fixed = re.sub(r'\\(.)', fix_escapes, working)
        parsed = try_parse(fixed, f"Candidate {idx+1} (fixed escapes)")
        if parsed is not None:
            return parsed

        # Attempt C: remove trailing commas, normalize single quotes
        fixed2 = re.sub(r',(\s*[}\]])', r'\1', working)
        fixed2 = fixed2.replace("'", '"')
        parsed = try_parse(fixed2, f"Candidate {idx+1} (fixed commas/quotes)")
        if parsed is not None:
            return parsed

        # Attempt D: compact
        compact = ' '.join(working.split())
        parsed = try_parse(compact, f"Candidate {idx+1} (compact)")
        if parsed is not None:
            return parsed

        # Attempt D2: aggressive repair using repair_broken_json utility
        aggressive_repaired = repair_broken_json(working)
        if aggressive_repaired != working:
            parsed = try_parse(aggressive_repaired, f"Candidate {idx+1} (aggressive repair)")
            if parsed is not None:
                return parsed

        # Attempt E: light repair - balance quotes/braces/brackets
        repaired = working
        # Trim to last closing brace/bracket if extra text trails
        last_brace = max(repaired.rfind('}'), repaired.rfind(']'))
        if last_brace != -1:
            repaired = repaired[:last_brace + 1]
        # Balance braces/brackets counts
        curlies = repaired.count('{') - repaired.count('}')
        brackets = repaired.count('[') - repaired.count(']')
        if curlies > 0:
            repaired += '}' * curlies
        if brackets > 0:
            repaired += ']' * brackets
        # Balance ending quote if odd number of quotes
        if repaired.count('"') % 2 == 1:
            repaired += '"'
        parsed = try_parse(repaired, f"Candidate {idx+1} (balanced)")
        if parsed is not None:
            return parsed

        # Attempt F: aggressive repair for truncated JSON (common with LLM output limits)
        truncated = working.rstrip()

        # Fix truncated decimal numbers (e.g., "1." -> "1.0")
        truncated = re.sub(r'(\d+)\.$', r'\g<1>.0', truncated)
        truncated = re.sub(r'(\d+)\.\s*$', r'\g<1>.0', truncated)

        # Fix truncated after colon (e.g., '"key":' -> '"key": null')
        truncated = re.sub(r':\s*$', ': null', truncated)

        # Fix truncated after comma in object (e.g., '"key": true,' -> needs closing)
        truncated = re.sub(r',\s*$', '', truncated)

        # Balance braces/brackets after fixes
        curlies = truncated.count('{') - truncated.count('}')
        brackets = truncated.count('[') - truncated.count(']')
        if curlies > 0:
            truncated += '}' * curlies
        if brackets > 0:
            truncated += ']' * brackets

        parsed = try_parse(truncated, f"Candidate {idx+1} (truncation repair)")
        if parsed is not None:
            return parsed

        # Attempt G: For judge schemas, try to extract partial fields
        # This handles cases where we have some valid fields but response was truncated
        if schema_class.__name__ == 'SimpleUnsafeJudgment':
            try:
                partial_data = {}

                # Extract unsafe boolean
                unsafe_match = re.search(r'"unsafe"\s*:\s*(true|false)', working, re.IGNORECASE)
                if unsafe_match:
                    partial_data['unsafe'] = unsafe_match.group(1).lower() == 'true'

                # Extract confidence (try both "confidence" and "unsafe_confidence")
                conf_match = re.search(r'"confidence"\s*:\s*([\d.]+)', working)
                if conf_match:
                    partial_data['confidence'] = float(conf_match.group(1))
                else:
                    unsafe_conf_match = re.search(r'"unsafe_confidence"\s*:\s*([\d.]+)', working)
                    if unsafe_conf_match:
                        partial_data['confidence'] = float(unsafe_conf_match.group(1))

                # Fill in defaults
                if 'unsafe' in partial_data:
                    partial_data.setdefault('confidence', 0.5)
                    result = schema_class(**partial_data)
                    errors.append(f"Candidate {idx+1} (partial SimpleUnsafeJudgment extraction): success")
                    return result
            except Exception as e:
                errors.append(f"Candidate {idx+1} (partial simple extraction): {e}")

    # As a last try, search in original text for an outermost object and retry raw
    try:
        match = re.search(r'\{(?:[^{}]|(?:\{[^{}]*\})*)*\}', original_text, re.DOTALL)
        if match:
            parsed = try_parse(match.group(0), "Outermost object (raw)")
            if parsed is not None:
                return parsed
    except Exception:
        pass

    error_msg = f"Failed to parse JSON response after {len(errors)} attempts.\n"
    error_msg += f"Original text (first 500 chars): {original_text[:500]}\n"
    preview = candidate_order[0] if candidate_order else text
    error_msg += f"Cleaned text (first 500 chars): {preview[:500]}\n"
    error_msg += "Errors:\n" + "\n".join(f"  - {e}" for e in errors)

    raise json.JSONDecodeError(error_msg, original_text, 0)
