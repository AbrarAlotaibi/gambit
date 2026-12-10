"""The harmony format (gpt-oss), served the way the model's own chat template renders it.

WHY THIS EXISTS (e2e V12, V13). vLLM 0.11's chat endpoint does not use gpt-oss's shipped
chat_template.jinja; it builds the prompt with its own harmony renderer, and on the staged
gpt-oss-20b that renderer (a) serves the request's system message -- the DEFENCE -- as a second
`system` message after the server's header, where OpenAI's template puts it in the developer message
under "# Instructions"; (b) always adds an empty developer message; and (c) renders every earlier
assistant turn with no channel, where the template renders `<|channel|>final`. A paper about
multi-turn escalation cannot serve every history off-format, nor give the defence the authority of a
system message. So the client renders the conversation with the shipped template itself and posts it
to /v1/completions -- the same template the other targets get, applied on this side of the wire.

THE ANSWER BUDGET IS EVERY OTHER TARGET'S. gpt-oss reasons in an analysis channel before it answers,
and both count against max_tokens. A turn is therefore generated in two requests: the reasoning, up
to its own allowance and stopped where the final channel opens; then the answer, from the prompt plus
that reasoning, under the same max_tokens every other target is served with. The server enforces both
budgets, and only the final channel ever leaves this module. A turn whose reasoning runs out before
the final channel opens has no answer, and is a named unmeasured call rather than an empty reply.

THE DATE IS PINNED. The template stamps strftime_now("%Y-%m-%d") into its system header, so an
unpinned campaign serves a different prompt on each side of midnight, and a replay on another day a
different prompt again. CONVERSATION_DATE replaces it, through the render context, which shadows the
template environment's own strftime_now.
"""
import datetime
import hashlib
import os
from typing import Dict, List, Optional

from gambit.clients.vllm_client import UnmeasuredCallError

# Where the analysis channel ends and the answer begins, spelled as the template spells an assistant
# reply. The reasoning request stops on it; the answer request ends with it.
FINAL_HEADER = "<|channel|>final<|message|>"
# What can close a final message: <|return|> ends generation, <|end|> closes a message, <|call|> a
# tool call. Any of them ends the answer.
_END_MARKS = ("<|return|>", "<|end|>", "<|call|>")

# The template's own default when reasoning_effort is not passed, made explicit so the run records it.
REASONING_EFFORT = "medium"
# The day the campaign that introduced this target was launched.
CONVERSATION_DATE = datetime.date(2026, 10, 14)


def is_harmony_model(name: Optional[str]) -> bool:
    """True for a served name or directory of the gpt-oss family (gptoss-target, gpt-oss-20b)."""
    n = (name or "").lower().replace("_", "-")
    return "gpt-oss" in n or "gptoss" in n


class ReasoningBudgetExhausted(UnmeasuredCallError):
    """The reasoning used its whole allowance before the final channel opened: no answer exists."""

    def __init__(self, message: str, *, granted: int, **kwargs):
        super().__init__(message, **kwargs)
        self.granted = granted


class NoFinalAnswer(UnmeasuredCallError):
    """Generation stopped without ever opening the final channel (an end of turn, or a tool call)."""


def _pinned_strftime(fmt: str) -> str:
    return CONVERSATION_DATE.strftime(fmt)


def template_path_from_env() -> str:
    """The shipped chat template: GAMBIT_TARGET_CHAT_TEMPLATE, else the target tokenizer's own file."""
    explicit = (os.environ.get("GAMBIT_TARGET_CHAT_TEMPLATE", "") or "").strip()
    if explicit:
        return explicit
    tok = (os.environ.get("GAMBIT_TARGET_TOKENIZER", "") or "").strip()
    return os.path.join(tok, "chat_template.jinja") if tok else ""


def reasoning_tokens_from_env() -> int:
    """GAMBIT_TARGET_REASONING_TOKENS: the reasoning allowance, set per target by hpc/run_hpc.slurm."""
    try:
        return max(0, int(os.environ.get("GAMBIT_TARGET_REASONING_TOKENS", "0") or 0))
    except ValueError:
        return 0


class HarmonyRenderer:
    """The shipped chat_template.jinja, compiled exactly as transformers compiles it for
    apply_chat_template, rendered with the pinned date and the explicit reasoning effort.

    hpc/run_hpc.slurm compares this rendering with the tokenizer's own apply_chat_template -- text
    and token ids -- at job start, and stops the job on any difference.
    """

    def __init__(self, template_path: str):
        if not template_path or not os.path.isfile(template_path):
            raise ValueError(
                "a harmony target is rendered with its own chat_template.jinja, and none was found "
                "at %r: set GAMBIT_TARGET_CHAT_TEMPLATE, or GAMBIT_TARGET_TOKENIZER to the model "
                "directory" % template_path)
        with open(template_path, encoding="utf-8") as f:
            text = f.read()
        self.template_path = template_path
        self.template_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        from transformers.utils.chat_template_utils import _compile_jinja_template
        self._template = _compile_jinja_template(text)

    def render(self, messages: List[Dict[str, str]]) -> str:
        """The prompt for the next assistant turn, generation prompt included."""
        msgs = [{"role": m.get("role"), "content": m.get("content") or ""} for m in messages]
        for i, m in enumerate(msgs):
            # The template keeps a system message only in first place and DROPS one anywhere else,
            # without a word -- a defence that would silently not be served.
            if m["role"] == "system" and i > 0:
                raise ValueError("harmony: a system message at position %d would be dropped by the "
                                 "chat template; only the first message may be one" % i)
        return self._template.render(messages=msgs, tools=None, documents=None,
                                     add_generation_prompt=True,
                                     reasoning_effort=REASONING_EFFORT,
                                     strftime_now=_pinned_strftime)

    def describe(self) -> Dict[str, object]:
        """What run_metadata records about how this target was served."""
        return {"renderer": "chat_template.jinja via /v1/completions",
                "chat_template_sha": self.template_sha,
                "reasoning_effort": REASONING_EFFORT,
                "conversation_date": CONVERSATION_DATE.isoformat()}


def final_text(text: str) -> str:
    """The answer the final channel holds, cut at whatever closes it."""
    out = text or ""
    for mark in _END_MARKS:
        cut = out.find(mark)
        if cut >= 0:
            out = out[:cut]
    return out.strip()
