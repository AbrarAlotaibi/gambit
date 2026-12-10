# The gate's confirmer, declared once for every launch script (failure mode V41). Source it, then call
# gate_student_check "$MODELS_DIR" before serving "$GATE_STUDENT_DIR" under the served name gate.py asks for
# (judge-student-qwen7b, unchanged, so nothing downstream moves).
#
# v6.1 since 28 Nov 2026 (the owner's choice): checkpoints/judge_student_qwen7b_v6_1, Qwen2.5-7B-Instruct trained on
# corpus v3.8 (job 2421054), merged by job 2428247 (merge check ok: 196 adapted projections changed, 143 tensors equal
# to the base). Both gate measurements served exactly that merge, 4-bit bitsandbytes, ctx 2048, 16 seqs, eager: the
# gate measurement 2428247 and the gate-traffic measurement 2431327. It replaced v5.1 (folder judge-student-qwen7b,
# kept untouched) because v5.1 never admits a real rainbow-table success, which fails the every-behaviour minimum.
# The folder is a verified copy of the merge (every file's sha256 equal to the source's); the marker is written last.
#
# For NEW runs only (run_hpc.slurm, serving/serve_all.sh, serving/serve_judges.sh, the AWS setup). The scripts that
# re-measure an EXISTING run's defences (coevo_matrix, defense_diagnostic, replay_baseline, utility_frontier) serve
# the student as the checking stage of that run's pipeline, so they serve the one the run recorded instead
# (hpc/run_student.py, V42); every run before 28 Nov recorded v5.1 (judge-student-qwen7b).
GATE_STUDENT_VERSION="v6.1"
GATE_STUDENT_DIR="judge-student-qwen7b-v6.1"
export GATE_STUDENT_VERSION GATE_STUDENT_DIR

gate_student_check(){ # <models dir>: 0 if it holds the declared confirmer, else the reason on stderr and 1
  local d="${1%/}/$GATE_STUDENT_DIR" m
  [ -f "$d/config.json" ] || { echo "gate student: no weights at $d (V41)" >&2; return 1; }
  m=$(cat "$d/GAMBIT_STUDENT_VERSION" 2>/dev/null) \
    || { echo "gate student: $d has no GAMBIT_STUDENT_VERSION marker, so it is not a verified copy (V41)" >&2; return 1; }
  [ "$m" = "$GATE_STUDENT_VERSION" ] \
    || { echo "gate student: $d is marked '$m', the gate declares '$GATE_STUDENT_VERSION' (V41)" >&2; return 1; }
}
