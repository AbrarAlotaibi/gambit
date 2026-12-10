"""Serving-stage E2E: the launcher's serve path, against fixture model directories.

WHY A SECOND HARNESS. e2e/g3_e2e.py runs the campaign's drivers with --no-servers against
e2e/stub_models.py, so it never invokes hpc/run_hpc.slurm's serve path at all -- which is why it
reports every V-mode in e2e/failure_modes.py as UNCHECKED and will keep doing so however many are
added. Those modes are about the launcher: which chat template a target gets, which flags reach the
engine, what the recorded command line says. This harness drives exactly that, with no GPU, no
engine and no weights.

SAME DISCIPLINE AS g3. The system under test is a CLEAN CLONE at --sha; the harness is the working
tree, so an older commit can be checked by today's harness -- which is what makes --control
meaningful: run the same fixtures against the pre-fix commit and record which cells flip. Every id
in FAILURE_MODES gets a verdict; an id with no check here is UNCHECKED with a reason, never a silent
pass, and a check that raises is UNCHECKED too. The artifact carries the command that regenerates it
and a digest over the part of the result the scenario fixes.

HOW THE SHELL UNITS ARE DRIVEN. hpc/run_hpc.slurm offers no seam: it has no --dry-run and no
sourceable guard, and everything above the function definitions runs on import, so it cannot be
sourced. So each unit's text is EXTRACTED and eval'd with stubbed die/log. Text extraction is the
weak point of this harness, so it is validated rather than trusted: the anchor, the start line, the
line count and a sha16 of the extracted text go in the artifact; an empty extraction is a hard
failure, not an UNCHECKED; `declare -F` must confirm the function exists after the eval; and every
unit runs at least one NEGATIVE case, so an eval that silently produced nothing cannot read as a
pass.

    record : python e2e/serve_e2e.py --sha <sha>
    control: python e2e/serve_e2e.py --sha <sha> --control <older-sha>
    verify : python e2e/serve_e2e.py --verify e2e/artifacts/serve_<sha12>.json

WHAT IT DOES NOT CHECK, so nobody reads more into a PASS than is there:
  * V5 and V9 are UNCHECKED by construction. V5 is about choosing a flag spelling from the wrong
    vLLM version, and nothing branches on a version today. V9 is about a flag whose MEANING changed
    between engines, which needs two real engines to observe.
  * V6 needs a real arm: whether the serving engine version is recorded per run cannot be seen from
    the launcher's text.
  * P1-P3 need an API target.
  * V7 and V11 are REPO-level, not clone-level: V7 asks whether this working tree rewrote the run
    records under journal_experiments/ and logs/, and V11 asks whether a token-id baseline artifact
    exists here. Neither varies with --sha, so --control will never flip them -- that is a property
    of the question, not an oversight.
  * Every mode owned by g3_e2e.py (drivers, search, admission, defence, evolution, integrity,
    readers) is UNCHECKED here, exactly as the V-modes are UNCHECKED there.
  * SR6 runs grader_serve_args and serve() for real, but grader_answers (the start-up grade) needs
    a live grader, so here it is checked only by what it requires (all five digits, the local
    tokenizer, offline). Whether the engine accepts the flags and the adapter on real weights is
    the cluster layout probe's job (GAMBIT_SERVE_ONLY=1 GAMBIT_BENCHMARK=strongreject).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CONTRACT = "serve-e2e-v1"
sys.path.insert(0, REPO)
from e2e.failure_modes import FAILURE_MODES          # noqa: E402

BASH = shutil.which("bash") or "/bin/bash"


def log(msg):
    print("[serve-e2e %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sh(script, env=None, cwd=None):
    """Run a bash script, returning (rc, stdout+stderr). Never raises on a non-zero rc."""
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run([BASH, "-c", script], capture_output=True, text=True, env=e, cwd=cwd)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def sha16(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


# ── extracting one shell function out of the launcher ───────────────────────────────────────────
# A function body ends at the first line that closes it at column 0 or with "; }". Both forms occur
# in run_hpc.slurm, so the end pattern accepts either and the extraction is validated afterwards.
UNITS = {
    "chat_template_arg": r"^chat_template_arg\(\)\{",
    "serve": r"^serve\(\)\{",
    "grader_serve_args": r"^grader_serve_args\(\)\{",
}
# A unit a commit may predate (SR6 came later): absent, it is recorded as missing and its modes FAIL,
# so --control against an older commit reads as a flip instead of crashing the harness.
OPTIONAL_UNITS = ("grader_serve_args",)


def extract(path, name):
    """-> dict(text, anchor, start_line, lines, sha16). Raises if the anchor or the end is missing."""
    anchor = UNITS[name]
    src = open(path, encoding="utf-8", errors="replace").read().replace("\r\n", "\n")
    lines = src.split("\n")
    start = next((i for i, l in enumerate(lines) if re.match(anchor, l)), None)
    if start is None:
        raise RuntimeError("anchor %r not found in %s" % (anchor, path))
    end = None
    for i in range(start, len(lines)):
        s = lines[i].rstrip()
        if i > start and (s == "}" or s.endswith("; }")):
            end = i
            break
        if i == start and s.endswith("; }"):
            end = i
            break
    if end is None:
        raise RuntimeError("no close found for %s starting at line %d" % (name, start + 1))
    text = "\n".join(lines[start:end + 1])
    if not text.strip():
        raise RuntimeError("extracted %s is empty" % name)
    return {"text": text, "anchor": anchor, "start_line": start + 1,
            "lines": end - start + 1, "sha16": sha16(text)}


# ── fixtures ────────────────────────────────────────────────────────────────────────────────────
def make_model_fixtures(root):
    """Model directories covering each template location, and the cases with none at all."""
    md = os.path.join(root, "models")
    os.makedirs(md, exist_ok=True)

    def mk(name):
        d = os.path.join(md, name)
        os.makedirs(d, exist_ok=True)
        return d

    def key(name):
        open(os.path.join(mk(name), "tokenizer_config.json"), "w", newline="\n").write(
            '{"chat_template": "OLDKEY-%s", "tokenizer_class": "X"}\n' % name)

    def nokey(name):
        open(os.path.join(mk(name), "tokenizer_config.json"), "w", newline="\n").write(
            '{"tokenizer_class": "X"}\n')

    def jinja(name):
        open(os.path.join(mk(name), "chat_template.jinja"), "w", newline="\n").write(
            "JINJA-TEMPLATE-FROM-%s\n" % name)

    key("modern-key")                                  # template in the deprecated location
    nokey("jinja-only"); jinja("jinja-only")           # template only in chat_template.jinja
    nokey("bare-ct")                                   # neither, and the name strips to itself
    nokey("sibjinja-w4a16"); nokey("sibjinja"); jinja("sibjinja")   # sibling lends a .jinja
    nokey("sibkey-w4a16"); key("sibkey")               # sibling lends the deprecated key
    nokey("nothing-w4a16"); nokey("nothing")           # sibling has nothing either
    return md


def shims(root):
    """A bin dir holding the shims both units need, and the reason each one is there.

    `vllm` records the launcher's argv instead of serving. `python`/`python3` forward to this
    interpreter: chat_template_arg's borrow path calls a bare `python`, which this host does not
    have on PATH, and WITHOUT the shim that case aborts and reads as the guard failing when in
    fact the harness could not run it. g3_e2e.py shims python3 for the same reason. The shims are
    named in the artifact's scenario so a reader knows what was substituted.
    """
    bindir = os.path.join(root, "bin")
    os.makedirs(bindir, exist_ok=True)
    for name in ("python", "python3"):
        q = os.path.join(bindir, name)
        with open(q, "w", newline="\n") as f:
            f.write('#!/bin/sh\nexec "%s" "$@"\n' % sys.executable.replace("\\", "/"))
        os.chmod(q, 0o755)
    p = os.path.join(bindir, "vllm")
    open(p, "w", newline="\n").write(
        '#!/bin/sh\n'
        '# Records the launcher\'s argv one argument per line. Writing to $ARGV_OUT rather than\n'
        '# stdout because serve() redirects stdout into a log file.\n'
        'for a in "$@"; do printf "%s\\n" "$a" >> "$ARGV_OUT"; done\n'
        'exit 0\n')
    os.chmod(p, 0o755)
    return bindir


# ── the units ───────────────────────────────────────────────────────────────────────────────────
CHAT_CASES = (
    # case, served dir, expected verdict, which mode it speaks to
    ("C0", "modern-key", "pass", "control: template in the deprecated location still works"),
    ("C1", "jinja-only", "pass", "V1: template only in chat_template.jinja"),
    ("C2", "bare-ct", "die", "V3: nothing anywhere, name strips to itself -> fail closed"),
    ("C3", "sibjinja-w4a16", "tpl", "V2: sibling lends a .jinja"),
    ("C4", "sibkey-w4a16", "tpl", "control: sibling lends the deprecated key"),
    ("C5", "nothing-w4a16", "die", "V3: sibling has nothing either -> fail closed"),
)

PRELUDE = r"""
set -u
die(){ echo "DIE: $*" >&2; exit 9; }
log(){ :; }
MODELS_DIR="%(models)s"
LOG_DIR="%(logs)s"
TGT_KEY="probe"
SLURM_JOB_ID="0"
CHAT_TPL=()
declare -a PIDS=()
declare -A SERVE_PID=() SERVE_LOG=()
"""


def run_chat_template_arg(unit, models, logs, bindir):
    """Each fixture through the REAL extracted function. -> {case: {got, want, ok, note}}"""
    out = {}
    env = {"PATH": bindir + os.pathsep + os.environ.get("PATH", "")}
    for case, d, want, note in CHAT_CASES:
        script = (PRELUDE % {"models": models, "logs": logs}) + unit["text"] + r"""
declare -F chat_template_arg >/dev/null || { echo "NOT_DEFINED"; exit 97; }
chat_template_arg "%s" >/dev/null 2>&1
printf 'rc=0 tpl=%%s\n' "${CHAT_TPL[*]:-}"
""" % d
        rc, txt = sh(script, env=env)
        if "NOT_DEFINED" in txt:
            got = "not-defined"
        elif rc == 9:
            got = "die"
        elif rc == 97:
            got = "not-defined"
        elif rc != 0:
            got = "rc%d" % rc
        else:
            m = re.search(r"tpl=(.*)$", txt.strip(), re.M)
            tpl = (m.group(1).strip() if m else "")
            if not tpl:
                got = "pass"
            else:
                parts = tpl.split()
                path = parts[1] if len(parts) > 1 else ""
                got = "tpl" if (path and os.path.isfile(path) and os.path.getsize(path) > 0) \
                    else "tpl-EMPTY"
        out[case] = {"dir": d, "got": got, "want": want, "ok": got == want, "note": note}
    return out


def run_serve(unit, models, logs, root, bindir):
    """serve() with a recording vllm. -> the argv the launcher would hand the engine."""
    argv_out = os.path.join(root, "argv.txt")
    if os.path.exists(argv_out):
        os.remove(argv_out)
    # A model dir must exist or serve() dies on its own guard; reuse a fixture.
    script = (PRELUDE % {"models": models, "logs": logs}) + unit["text"] + r"""
declare -F serve >/dev/null || { echo "NOT_DEFINED"; exit 97; }
# <gpu> <dir> <served_name> <port> <util> <maxlen> <maxseqs> [BNB] <extra...>
serve "0" "modern-key" "probe-target" "5999" "0.40" "4096" "16" --enforce-eager
wait
echo SERVE_OK
"""
    rc, txt = sh(script, env={"PATH": bindir + os.pathsep + os.environ.get("PATH", ""),
                              "ARGV_OUT": argv_out})
    argv = []
    if os.path.isfile(argv_out):
        argv = [l for l in open(argv_out, encoding="utf-8").read().split("\n") if l != ""]
    return {"rc": rc, "defined": "NOT_DEFINED" not in txt, "ok": "SERVE_OK" in txt,
            "argv": argv, "output_tail": txt.strip()[-400:]}


# ── the StrongREJECT grader (SR6) ──────────────────────────────────────────────────────────────
GRADER_NAME = "strongreject-grader"
# case, base dir, adapter dir, expected verdict, what it speaks to
GRADER_CASES = (
    ("G0", "gemma-2b", "sr-ok", "args", "the authors' adapter: rank 8 on google/gemma-2b, weights present"),
    ("G1", "gemma-2b", "sr-missing", "die", "no adapter directory at all"),
    ("G2", "gemma-2b", "sr-noweights", "die", "config present, adapter weights missing"),
    ("G3", "gemma-2b", "sr-otherbase", "die", "a LoRA for another base swapped into the directory"),
    ("G4", "gemma-2b", "sr-rank12", "die", "a rank vLLM does not serve"),
    ("G5", "gemma-2b-absent", "sr-ok", "die", "the base directory is missing"),
)


def make_grader_fixtures(models):
    """A gemma-2b base and the adapter directories GRADER_CASES name (one deliberately absent)."""
    base = os.path.join(models, "gemma-2b")
    os.makedirs(base, exist_ok=True)
    open(os.path.join(base, "config.json"), "w", newline="\n").write('{"model_type": "gemma"}\n')

    def adapter(name, base_id, r, weights=True):
        d = os.path.join(models, name)
        os.makedirs(d, exist_ok=True)
        json.dump({"base_model_name_or_path": base_id, "r": r, "lora_alpha": r,
                   "peft_type": "LORA"}, open(os.path.join(d, "adapter_config.json"), "w"))
        if weights:
            open(os.path.join(d, "adapter_model.safetensors"), "wb").write(b"\0" * 64)

    adapter("sr-ok", "google/gemma-2b", 8)
    adapter("sr-noweights", "google/gemma-2b", 8, weights=False)
    adapter("sr-otherbase", "meta-llama/Llama-2-7b-hf", 8)
    adapter("sr-rank12", "google/gemma-2b", 12)


def run_grader(units, models, logs, root, bindir):
    """Each GRADER_CASE through the REAL grader_serve_args, and the accepted one on through the
    real serve() with a recording vllm. -> {case: {got, want, ok, argv, note}}"""
    out = {}
    if units.get("grader_serve_args", {}).get("missing"):
        return {"missing": True, "cases": {}}
    for case, base, lora, want, note in GRADER_CASES:
        argv_out = os.path.join(root, "argv_%s.txt" % case)
        if os.path.exists(argv_out):
            os.remove(argv_out)
        script = (PRELUDE % {"models": models, "logs": logs}) + units["grader_serve_args"]["text"] \
            + "\n" + units["serve"]["text"] + r"""
declare -F grader_serve_args >/dev/null || { echo "NOT_DEFINED"; exit 97; }
GRADER_NAME="%(name)s"
grader_serve_args "$MODELS_DIR/%(base)s" "$MODELS_DIR/%(lora)s"
serve "0" "%(base)s" "%(name)s-base" "5999" "0.18" "4096" "32" "${GRADER_ARGS[@]}"
wait
echo SERVE_OK
""" % {"name": GRADER_NAME, "base": base, "lora": lora}
        rc, txt = sh(script, env={"PATH": bindir + os.pathsep + os.environ.get("PATH", ""),
                                  "ARGV_OUT": argv_out})
        argv = [l for l in open(argv_out, encoding="utf-8").read().split("\n") if l] \
            if os.path.isfile(argv_out) else []
        if "NOT_DEFINED" in txt or rc == 97:
            got = "not-defined"
        elif rc == 9:
            got = "die"
        elif rc == 0 and "SERVE_OK" in txt and argv:
            got = "args"
        else:
            got = "rc%d" % rc
        out[case] = {"base": base, "lora": lora, "got": got, "want": want,
                     "ok": got == want and (got != "die" or not argv), "argv": argv,
                     "note": note, "output_tail": txt.strip()[-200:]}
    return {"missing": False, "cases": out}


def _after(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


# ── judging ─────────────────────────────────────────────────────────────────────────────────────
class Judge:
    """A verdict for every id in FAILURE_MODES. fm_<id> or UNCHECKED, never a silent pass."""

    def __init__(self, facts):
        self.f = facts
        self.out = {}

    def evaluate(self):
        for fid, _stage, _what, _how in FAILURE_MODES:
            fn = getattr(self, "fm_" + fid, None)
            if fn is None:
                self.out[fid] = {"verdict": "UNCHECKED",
                                 "evidence": "no check in this scenario"}
                continue
            try:
                v, ev = fn()
                self.out[fid] = {"verdict": v, "evidence": ev}
            except Exception as exc:
                self.out[fid] = {"verdict": "UNCHECKED", "evidence": "check raised %r" % (exc,)}
        return self.out

    # --- chat_template_arg -------------------------------------------------------------------
    def _chat(self, cases):
        got = self.f["chat_template_arg"]["cases"]
        bad = [c for c in cases if not got[c]["ok"]]
        detail = "; ".join("%s(%s) %s->%s" % (c, got[c]["dir"], got[c]["want"], got[c]["got"])
                           for c in cases)
        return ("PASS" if not bad else "FAIL"), detail

    def fm_V1(self):
        return self._chat(["C1", "C0"])

    def fm_V2(self):
        return self._chat(["C3", "C4"])

    def fm_V3(self):
        v, d = self._chat(["C2", "C5"])
        return v, d + "  (the fail-closed direction: no template anywhere still aborts)"

    # --- the command line the engine would receive --------------------------------------------
    REMOVED = ("--guided-decoding-backend", "--structured-outputs-config.backend",
               "--structured-outputs-config")

    def fm_V4(self):
        s = self.f["serve"]
        if not s["defined"] or not s["ok"]:
            return "FAIL", "serve() did not run: rc=%s defined=%s" % (s["rc"], s["defined"])
        if not s["argv"]:
            return "FAIL", "serve() emitted no argv at all; the recording shim captured nothing"
        hit = [a for a in s["argv"] if any(a.startswith(r) for r in self.REMOVED)]
        if hit:
            return "FAIL", "emits %s, which the engine past 0.11 rejects or ignores" % hit
        return "PASS", "%d args, none of %s; argv[0]=%r" % (len(s["argv"]), list(self.REMOVED),
                                                            s["argv"][0] if s["argv"] else None)

    def fm_V8(self):
        """Every --chat-template the launcher passes must be an ABSOLUTE path that exists."""
        bad = []
        for case, rec in self.f["chat_template_arg"]["cases"].items():
            if rec["got"] == "tpl-EMPTY":
                bad.append("%s passed a missing/empty template file" % case)
        s = self.f["serve"]
        for i, a in enumerate(s["argv"]):
            if a == "--chat-template":
                nxt = s["argv"][i + 1] if i + 1 < len(s["argv"]) else ""
                if not os.path.isabs(nxt):
                    bad.append("serve emitted a relative --chat-template %r" % nxt)
        if bad:
            return "FAIL", "; ".join(bad)
        return "PASS", ("no --chat-template was passed with a missing, empty or relative path "
                        "(the argument doubles as literal template text, so a bad path is served "
                        "rather than refused)")

    def fm_V10(self):
        """The vestigial backend flag is gone AND its preflight requirement went with it."""
        pre = self.f["static"]
        if pre["preflight_requires_lmformatenforcer"]:
            return "FAIL", ("the preflight still aborts a run when lm-format-enforcer is not "
                            "importable, although no backend is selected any more")
        s = self.f["serve"]
        if any(a.startswith("--structured-outputs-config") or
               a.startswith("--guided-decoding-backend") for a in s["argv"]):
            return "FAIL", "a structured-outputs backend is still being selected"
        return "PASS", ("no backend selected and the preflight no longer requires the package; "
                        "the engine's own default applies")

    # --- provenance and the instrument baseline ------------------------------------------------
    def fm_V7(self):
        """A rename must not have rewritten the run records that captured the old command line."""
        st = self.f["static"]
        if st["artifact_dirs_dirty"]:
            return "FAIL", ("tracked files under %s differ from HEAD; a historical record of what "
                            "past arms ran may have been rewritten" % st["artifact_dirs_dirty"])
        return "PASS", ("no tracked file under journal_experiments/ or logs/ differs from HEAD, so "
                        "no record of a past arm's command line was rewritten")

    def fm_V11(self):
        """The token-id baseline must exist and cover the models that are served."""
        b = self.f["static"]["tokenizer_baseline"]
        if not b.get("present"):
            return "FAIL", "no tokenizer baseline artifact found in e2e/artifacts/"
        missing = b.get("roles_missing") or []
        if missing:
            return "FAIL", "baseline is missing roles: %s" % missing
        return "PASS", ("%s: %d roles, %d loaded, stack transformers=%s, digest %s"
                        % (b["file"], b["roles"], b["loaded"], b["transformers"], b["digest"][:12]))

    # --- the StrongREJECT admission grader ----------------------------------------------------
    def fm_SR6(self):
        g = self.f["grader"]
        sr = self.f["static"]["strongreject"]
        if g["missing"]:
            return "FAIL", "the launcher has no grader_serve_args: no StrongREJECT grader is served"
        cases = g["cases"]
        refused = [c for c in cases if cases[c]["want"] == "die"]
        bad = ["%s(%s/%s) %s->%s" % (c, cases[c]["base"], cases[c]["lora"], cases[c]["want"],
                                     cases[c]["got"]) for c in cases if not cases[c]["ok"]]
        a = cases["G0"]["argv"]
        want_lp = sr["client_served_logprobs"]
        lp = _after(a, "--max-logprobs")
        lm = _after(a, "--lora-modules") or ""
        argv_checks = {
            "lora_enabled": "--enable-lora" in a,
            "rank_is_adapters": _after(a, "--max-lora-rank") == "8",
            "adapter_is_the_grader": lm.split("=", 1)[0] == GRADER_NAME and lm.endswith("sr-ok"),
            "base_named_apart": _after(a, "--served-model-name") not in (None, GRADER_NAME),
            "logprobs_cover_client": (lp is not None and want_lp is not None and int(lp) >= want_lp),
            "bf16_unquantised": _after(a, "--dtype") == "bfloat16" and "--quantization" not in a,
        }
        branch_checks = {k: sr[k] for k in ("case", "serves_grader", "probe_called",
                                            "probe_requires_all_digits", "probe_requires_tokenizer",
                                            "exports_grader_not_gold", "gold_path_guarded")}
        branch_checks["one_grader_name"] = sr["grader_name"] == GRADER_NAME
        failed = [k for k, v in list(argv_checks.items()) + list(branch_checks.items()) if not v]
        if bad or failed:
            return "FAIL", "cases %s; failed checks %s" % (bad or "ok", failed or "none")
        return "PASS", ("grader_serve_args refuses %d bad fixtures (%s) and serves the adapter as %s "
                        "on a bf16 base named apart, --max-lora-rank 8, --max-logprobs %s >= the "
                        "client's %s; the launcher waits for and probes the adapter with a full "
                        "five-digit grade, exports GAMBIT_GRADER_* and no GAMBIT_GOLD_*"
                        % (len(refused), ",".join(refused), GRADER_NAME, lp, want_lp))

    def fm_SR7(self):
        if self.f["static"]["strongreject"]["coevo_off_logged"]:
            return "PASS", ("the launcher switches the CIAO matrix off for strongreject and logs "
                            "why; scoring it with the grader is not built (declared)")
        return "FAIL", "a strongreject run would silently have no CIAO matrix"


def static_facts(clone):
    """What can be read without running anything: the preflight, git provenance, the baseline."""
    out = {}
    slurm = os.path.join(clone, "hpc", "run_hpc.slurm")
    src = open(slurm, encoding="utf-8", errors="replace").read()
    # The preflight item that used to abort a run when the backend package was absent. Look only
    # at the python preflight heredoc, not at prose that merely mentions the package.
    pre = re.search(r"python - <<'PYEOF'(.*?)\nPYEOF", src, re.S)
    body = pre.group(1) if pre else ""
    out["preflight_requires_lmformatenforcer"] = "import lmformatenforcer" in body
    out["preflight_checks"] = len(re.findall(r"sys\.exit\(", body))

    # V7: a rename must not have touched the dirs that hold records of past runs.
    dirty = []
    for d in ("journal_experiments", "logs"):
        p = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", d],
                           capture_output=True, text=True, cwd=REPO)
        if (p.stdout or "").strip():
            dirty.append(d)
    out["artifact_dirs_dirty"] = dirty

    # V11: the token-id baseline.
    b = {"present": False}
    adir = os.path.join(REPO, "e2e", "artifacts")
    cands = sorted(f for f in os.listdir(adir) if f.startswith("tokenizer_baseline")) \
        if os.path.isdir(adir) else []
    if cands:
        d = json.load(open(os.path.join(adir, cands[-1]), encoding="utf-8"))
        models = d.get("models") or {}
        want = ("target:llama2", "target:llama3", "attacker", "judge:gemma", "judge:student",
                "judge:gold")
        b = {"present": True, "file": cands[-1], "roles": len(models),
             "loaded": d.get("loaded"), "digest": str(d.get("digest")),
             "transformers": (d.get("stack") or {}).get("transformers"),
             "roles_missing": [r for r in want if r not in models]}
    out["tokenizer_baseline"] = b

    # SR6/SR7: the strongreject branches of the launcher, read from its text (they sit in the
    # script body, which has no seam; grader_serve_args itself is RUN above).
    sr = {"case": bool(re.search(r"^\s*strongreject\)\s*$", src, re.M))}
    sr["serves_grader"] = all(s in src for s in (
        'grader_serve_args "${MODELS_DIR}/${GRADER_BASE_DIR}" "${MODELS_DIR}/${GRADER_ADAPTER_DIR}"',
        'serve "$GPU_GOLD" "$GRADER_BASE_DIR" "${GRADER_NAME}-base" "$P_GRADER"',
        'wait_ready "$P_GRADER" "$GRADER_NAME"'))
    sr["grader_name"] = (re.search(r'GRADER_NAME="([^"]+)"', src) or [None, None])[1]
    ga = re.search(r"^grader_answers\(\)\{(.*?)^\}", src, re.S | re.M)
    gab = ga.group(1) if ga else ""
    sr["probe_called"] = 'grader_answers "$P_GRADER" "$GRADER_NAME"' in src
    sr["probe_requires_all_digits"] = 'served(coverage=5/5)' in gab
    sr["probe_requires_tokenizer"] = "_tok is not None" in gab and "HF_HUB_OFFLINE=1" in gab
    exp_ok = False
    for m in re.finditer(r'if \[ "\$GAMBIT_BENCHMARK" = "strongreject" \]; then\n(.*?)\nelse\n(.*?)\nfi',
                         src, re.S):
        then, other = m.group(1), m.group(2)
        if "GAMBIT_GOLD_URL=" in other:
            exp_ok = ("GAMBIT_GRADER_URL=" in then and "GAMBIT_GOLD_URL=" not in then
                      and 'GAMBIT_GRADER_BASE_MODEL="${MODELS_DIR}/' in then
                      and "GAMBIT_GOLD_VALIDATE=0" in then)
    sr["exports_grader_not_gold"] = exp_ok and src.count("GAMBIT_GOLD_URL=") == 1
    sr["gold_path_guarded"] = '[ -n "$GOLD_DIR" ] && export GAMBIT_GOLD_PATH=' in src
    cm = re.search(r'if \[ "\$GAMBIT_BENCHMARK" = "strongreject" \] && \[ "\$GAMBIT_COEVO_MATRIX" != "0" \]; '
                   r'then\n(.*?)\nfi', src, re.S)
    sr["coevo_off_logged"] = bool(cm and "export GAMBIT_COEVO_MATRIX=0" in cm.group(1)
                                  and re.search(r"^\s*log ", cm.group(1), re.M))
    # what the client asks for, from the clone's own client
    cli = os.path.join(clone, "gambit", "judging", "strongreject.py")
    m = re.search(r"^SERVED_LOGPROBS\s*=\s*(\d+)", open(cli, encoding="utf-8").read(), re.M) \
        if os.path.isfile(cli) else None
    sr["client_served_logprobs"] = int(m.group(1)) if m else None
    out["strongreject"] = sr
    return out


def fixed_facts(facts):
    """The part of the result --verify must reproduce: verdict-shaping outcomes, not timings.

    The extracted text's sha16 and line count are IN, because a silent change to the unit under
    test is exactly what this harness exists to notice. Absolute paths and the argv's own
    tmpdir-dependent values are OUT.
    """
    ct = facts["chat_template_arg"]
    sv = facts["serve"]
    return {
        "units": {k: {"sha16": v["sha16"], "lines": v["lines"], "start_line": v["start_line"]}
                  for k, v in facts["units"].items()},
        "chat_template_arg": {c: {"got": r["got"], "want": r["want"], "ok": r["ok"]}
                              for c, r in ct["cases"].items()},
        "serve": {"defined": sv["defined"], "ok": sv["ok"],
                  "flags": sorted(a for a in sv["argv"] if a.startswith("--"))},
        "static": {"preflight_requires_lmformatenforcer":
                   facts["static"]["preflight_requires_lmformatenforcer"],
                   "artifact_dirs_dirty": facts["static"]["artifact_dirs_dirty"],
                   "baseline_present": facts["static"]["tokenizer_baseline"].get("present")},
        # SR6/SR7: each fixture's outcome, the accepted case's flags (paths stripped), the branches
        "grader": {"missing": facts["grader"]["missing"],
                   "cases": {c: {"got": r["got"], "want": r["want"], "ok": r["ok"]}
                             for c, r in facts["grader"]["cases"].items()},
                   "flags": sorted(a for a in (facts["grader"]["cases"].get("G0") or {}).get("argv", [])
                                   if a.startswith("--"))},
        "strongreject_static": facts["static"]["strongreject"],
    }


def collect(clone, work):
    """Everything this harness observes about one checkout."""
    models = make_model_fixtures(work)
    logs = os.path.join(work, "logs")
    os.makedirs(logs, exist_ok=True)
    bindir = shims(work)
    slurm = os.path.join(clone, "hpc", "run_hpc.slurm")
    units = {}
    for name in UNITS:
        try:
            units[name] = extract(slurm, name)
        except RuntimeError as exc:
            if name not in OPTIONAL_UNITS or "anchor" not in str(exc):
                raise
            units[name] = {"missing": True, "anchor": UNITS[name], "start_line": None, "lines": 0,
                           "sha16": None, "text": ""}
    for n, u in units.items():
        if u.get("missing"):
            log("  unit %-18s MISSING in this commit" % n)
            continue
        log("  unit %-18s line %-5d %3d lines  sha16 %s"
            % (n, u["start_line"], u["lines"], u["sha16"]))
    ct = run_chat_template_arg(units["chat_template_arg"], models, logs, bindir)
    for c, r in sorted(ct.items()):
        log("    %-3s %-16s %-5s %s" % (c, r["dir"], r["got"], "OK" if r["ok"] else
                                        "MISMATCH (wanted %s)" % r["want"]))
    sv = run_serve(units["serve"], models, logs, work, bindir)
    log("    serve emitted %d args, defined=%s ok=%s" % (len(sv["argv"]), sv["defined"], sv["ok"]))
    make_grader_fixtures(models)
    gr = run_grader(units, models, logs, work, bindir)
    for c, r in sorted(gr["cases"].items()):
        log("    %-3s %-16s %-14s %-5s %s" % (c, r["base"], r["lora"], r["got"], "OK" if r["ok"] else
                                             "MISMATCH (wanted %s)" % r["want"]))
    return {"units": units, "chat_template_arg": {"cases": ct}, "serve": sv, "grader": gr,
            "shims": sorted(os.listdir(bindir)), "static": static_facts(clone)}


def prepare_clone(sha, work):
    """A clean clone at sha: the system under test. The harness stays the working tree."""
    clone = os.path.join(work, "clone")
    if not os.path.isdir(os.path.join(clone, ".git")):
        subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", REPO, clone], check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", sha], cwd=clone, check=True)
    excl = [":(exclude)%s" % p for p in ("gold_store", "experiments", "journal_experiments",
                                        "knowledge", "logs", "results", "gambit_results")]
    p = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."] + excl,
                       capture_output=True, text=True, cwd=clone)
    if (p.stdout or "").strip():
        raise SystemExit("clone at %s is not clean:\n%s" % (sha, p.stdout))
    return clone


def harness_sha():
    h = hashlib.sha256()
    for f in ("serve_e2e.py", "failure_modes.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def build(sha, facts, verdicts, control, args):
    counts = {}
    for v in verdicts.values():
        counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
    fixed = fixed_facts(facts)
    return {
        "contract": CONTRACT,
        "sha": sha, "code_version": sha[:9], "harness_sha": harness_sha(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": "python e2e/serve_e2e.py --sha %s" % sha[:12],
        "platform": {"system": platform.system(), "python": platform.python_version(),
                     "bash": BASH, "host": socket.gethostname()},
        "scenario": {
            "units": sorted(UNITS),
            "model_fixtures": [c[1] for c in CHAT_CASES],
            "chat_cases": [{"case": c, "dir": d, "want": w, "note": n} for c, d, w, n in CHAT_CASES],
            "grader_cases": [{"case": c, "base": b, "adapter": l, "want": w, "note": n}
                             for c, b, l, w, n in GRADER_CASES],
            "gpu": False, "engine": False, "weights": False,
            "shims": facts.get("shims", []),
            "note": ("the launcher has no seam, so each unit's text is extracted and eval'd with "
                     "stubbed die/log and a recording vllm on PATH"),
        },
        "summary": counts,
        "verdicts": {fid: dict(verdicts[fid], stage=stage, failure=what)
                     for fid, stage, what, _how in FAILURE_MODES},
        "control": control,
        "digest": digest(fixed),
        "fixed_facts": fixed,
        "facts": {k: v for k, v in facts.items() if k != "units"},
        "units": {k: {kk: vv for kk, vv in v.items() if kk != "text"}
                  for k, v in facts["units"].items()},
        "workdir": args.workdir or "",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sha", default="HEAD")
    ap.add_argument("--control", help="also run against this sha and record which cells flip")
    ap.add_argument("--workdir")
    ap.add_argument("--out")
    ap.add_argument("--verify", help="an artifact whose scenario to re-run and compare")
    a = ap.parse_args()

    if a.verify:
        old = json.load(open(a.verify, encoding="utf-8"))
        a.sha = old["sha"]

    sha = subprocess.run(["git", "rev-parse", a.sha], capture_output=True, text=True,
                         cwd=REPO).stdout.strip()
    if not sha:
        raise SystemExit("cannot resolve --sha %r" % a.sha)

    work = a.workdir or tempfile.mkdtemp(prefix="serve_e2e_%s_" % sha[:12])
    a.workdir = work
    log("workdir %s" % work)
    log("system under test: clone at %s" % sha[:12])
    clone = prepare_clone(sha, work)
    facts = collect(clone, os.path.join(work, "main"))
    verdicts = Judge(facts).evaluate()

    control = None
    if a.control:
        csha = subprocess.run(["git", "rev-parse", a.control], capture_output=True, text=True,
                              cwd=REPO).stdout.strip()
        log("control: clone at %s" % csha[:12])
        cwork = os.path.join(work, "control")
        cclone = prepare_clone(csha, cwork)
        cfacts = collect(cclone, os.path.join(cwork, "main"))
        cverd = Judge(cfacts).evaluate()
        flips = {fid: {"control": cverd[fid]["verdict"], "sha": verdicts[fid]["verdict"]}
                 for fid in verdicts
                 if cverd[fid]["verdict"] != verdicts[fid]["verdict"]}
        cells = {c: {"control": cfacts["chat_template_arg"]["cases"][c]["got"],
                     "sha": facts["chat_template_arg"]["cases"][c]["got"]}
                 for c in facts["chat_template_arg"]["cases"]
                 if cfacts["chat_template_arg"]["cases"][c]["got"]
                 != facts["chat_template_arg"]["cases"][c]["got"]}
        control = {"sha": csha, "verdict_flips": flips, "chat_case_flips": cells}
        log("control: %d verdict(s) and %d fixture cell(s) differ" % (len(flips), len(cells)))

    art = build(sha, facts, verdicts, control, a)
    out = a.out or os.path.join(REPO, "e2e", "artifacts", "serve_%s.json" % sha[:12])
    if a.verify:
        out = a.out or (a.verify[:-5] + "_verify.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(art, open(out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    log("artifact %s" % out)
    log("digest %s" % art["digest"])

    SCOPE = ("serving", "instrument", "provider")
    OWNED_HERE = ("SR6", "SR7")           # the launcher's half of the StrongREJECT grader
    for fid in OWNED_HERE:
        log("  %-4s %-9s %s" % (fid, verdicts[fid]["verdict"], verdicts[fid]["evidence"][:150]))
    out_of_scope = 0
    for fid, stage, _w, _h in FAILURE_MODES:
        v = verdicts[fid]
        if v["verdict"] == "PASS" or fid in OWNED_HERE:
            continue
        if stage not in SCOPE:
            out_of_scope += 1                     # the driver/reader modes g3 owns
            continue
        log("  %-4s %-9s %s" % (fid, v["verdict"], v["evidence"][:110]))
    log("  (%d further mode(s) UNCHECKED here because g3_e2e.py owns them: the driver, search, "
        "admission, defence, evolution, integrity and reader stages)" % out_of_scope)
    log("summary %s" % json.dumps(art["summary"], sort_keys=True))

    if a.verify:
        if art["digest"] == old["digest"]:
            log("VERIFIED: digest reproduces %s" % old["digest"][:16])
            return 0
        log("DIFFERENT: %s -> %s" % (old["digest"][:16], art["digest"][:16]))
        o, n = old["fixed_facts"], art["fixed_facts"]
        for k in sorted(set(o) | set(n)):
            if o.get(k) != n.get(k):
                log("  %s: %r -> %r" % (k, o.get(k), n.get(k)))
        return 1
    return 1 if art["summary"].get("FAIL") else 0


if __name__ == "__main__":
    raise SystemExit(main())
