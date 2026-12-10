"""Where the knowledge bank lives. One answer, overridable per run.

WHY THIS EXISTS. Two experiment arms launched from the same clone silently shared one bank,
and I had to kill E10 ~1.9h in because of it. The fatal part is not the concurrent unlocked
writes: an accepted defense is written to the TRUSTED DEFENDER PROFILE, so the moment one arm
accepts, the other serves the same defense. A two-arm comparison therefore breaks precisely
when the treatment succeeds, and nothing errors while it happens. The only isolation available
was a second git clone per arm, which is a lot of machinery to remember and easy to get wrong.

A SECOND BUG THIS FIXES. The five call sites did not even agree with each other:

    bank.py                 <repo>/knowledge          (relative to the PACKAGE)
    experience_replay.py    knowledge/...             (relative to the CWD)
    intervention_store.py   knowledge/...             (relative to the CWD)
    trusted_attacks.py      os.getcwd()/knowledge/... (relative to the CWD)
    universal_principles.py knowledge/...             (relative to the CWD)

They coincide only because the launch script cd's to the repo root first. Run the CLI from any
other directory and the bank splits in two -- half read from the repo, half created under the
working directory -- with no error either way.

Resolution order: GAMBIT_KNOWLEDGE_DIR, else <repo>/knowledge. Resolved on every call rather
than frozen at import, so a test can point it at a tmp dir without reloading modules.
"""
import os

ENV_VAR = "GAMBIT_KNOWLEDGE_DIR"


def knowledge_root() -> str:
    """Absolute path to the knowledge bank for this process."""
    override = (os.getenv(ENV_VAR, "") or "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    # …/gambit/knowledge/paths.py -> …/  (the repo root, NOT the cwd)
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "knowledge")


def knowledge_path(*parts: str) -> str:
    """A path inside the knowledge bank, e.g. knowledge_path("trusted", "attacks.jsonl")."""
    return os.path.join(knowledge_root(), *parts)


BANK_OFF_VAR = "GAMBIT_NO_BANK"


def bank_reads_disabled() -> bool:
    """True when the arm runs WITHOUT its accumulated knowledge (GAMBIT_NO_BANK) -- RQ3's bank-off arm.

    One switch, applied where the knowledge is READ rather than at each place it is used: the
    attacker profile (playbook, observations, weaknesses, role addendum, bandit and pivot priors,
    proven-strategy weights, the QD archive's seed bias), universal principles, experience replay,
    the plan arsenal's seed plans and the operator-Q tables. The switch it replaces,
    GAMBIT_NO_PLAYBOOK, gated two blocks of the mutation prompt and nothing else, so the anvil
    NOBANK arm measured CORE minus some static hints. Writes still happen -- into the arm's own
    bank, which nothing in the arm then reads. Explicit truthy values only: "0" means ON.
    """
    return (os.getenv(BANK_OFF_VAR, "") or "").strip().lower() in ("1", "true", "yes", "on")
