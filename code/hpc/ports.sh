# Port claiming, shared by every job that serves models.
#
# WHY THIS IS NOT OPTIONAL. Ports are NODE-wide, not per-allocation, so two jobs of the same
# user that land on one node compete for the same five. The failure is not loud: the second
# job's vLLM cannot bind, while a readiness check is satisfied by the FIRST job's servers
# already answering, so every endpoint reports ready in the same second and the run silently
# drives someone else's models.
#
# It has gone both ways. On 12 Sep six jobs shared two nodes at offset 0 and all six died.
# Before that, the frontier job measured its whole utility table through a student judge
# belonging to an unrelated run -- the numbers were right by luck, and nothing in the job
# could have reproduced them. Borrowing is as bad as colliding; the point is that a job must
# own what it talks to.
#
# The claim is deterministic FIRST and searching second: a job starts at the block its job id
# picks, so concurrent jobs land on different blocks without coordinating and a reader can
# predict which block a job owns. The scan and the atomic mkdir are the backstop for the case
# where two ids pick the same block anyway.

port_free(){ # <port> -- true when nothing is LISTENING on it
  ! (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

# _lock_owner_id -- what a lock records about its holder. The KIND is part of the record because a
# slurm job id and a shell pid are both bare integers and only one mechanism can test each: a
# job id handed to kill -0 names no process, so a live job read that way looked long dead.
# A slurm holder records its shell's pid as well: one job id can hold several claimers at once
# (two scripts run inside one salloc, two steps of one allocation), so the id alone cannot tell
# a live second claimer of this job from the leftover of a requeued run of it.
_lock_owner_id(){ if [ -n "${SLURM_JOB_ID:-}" ]; then echo "slurm:${SLURM_JOB_ID}:$$"; else echo "pid:$$"; fi; }

# _slurm_job_gone <jobid> -- true only when the controller says the job has ended. No squeue, or a
# controller that does not answer, is not an answer.
_slurm_job_gone(){
  local out rc
  command -v squeue >/dev/null 2>&1 || return 1
  out="$(squeue -h -o %i -j "$1" 2>&1)"; rc=$?
  if [ "$rc" -eq 0 ]; then [ -z "$out" ]; return; fi   # listed = pending/running/completing
  case "$out" in *"Invalid job id"*) return 0 ;; esac  # purged from the controller: long gone
  return 1
}

# _lock_owner_gone <owner> -- true only on POSITIVE evidence that the job a lock names has ended.
# Free ports are not that evidence: a live job that has claimed but not yet bound looks exactly
# like a dead one from the ports. Anything uncertain (no squeue, the controller does not answer,
# an id of unknown kind) counts as alive, so the worst a doubt costs is one skipped block, never
# two jobs on one.
_lock_owner_gone(){
  local owner="$1" id pid=""
  [ -n "$owner" ] || return 0                          # no id recorded: died between mkdir and write
  id="${owner#*:}"
  case "$owner" in
      slurm:*:*) pid="${id#*:}"; id="${id%%:*}"
                 case "$pid" in ''|*[!0-9]*) return 1 ;; esac ;;
  esac
  case "$id" in ''|*[!0-9]*) return 1 ;; esac          # unreadable: not evidence of anything
  case "$owner" in
      slurm:*)
          # A lock naming THIS job is not a leftover on the id alone. A requeued job keeps its id,
          # but so does a second claimer inside the same allocation that has claimed and not yet
          # bound, and squeue calls both running. Only the holder's pid separates them (/tmp is
          # node-local, so it is this node's pid). A lock recorded without one counts as alive
          # while the job runs: one skipped block, never two claimers on one.
          if [ "$id" = "${SLURM_JOB_ID:-}" ]; then
              [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null
              return
          fi
          _slurm_job_gone "$id" ;;
      pid:*)   ! kill -0 "$id" 2>/dev/null ;;          # /tmp is node-local, so the pid is this node's
      *:*)     return 1 ;;
      # A bare id, written before the kind was recorded: it is gone only if it is gone under
      # BOTH readings, so whichever it really was, its holder has ended.
      *)       _slurm_job_gone "$id" && ! kill -0 "$id" 2>/dev/null ;;
  esac
}

# claim_port_block <port...> -- sets PORT_OFFSET and PORT_LOCK, or returns 1.
# Every port the caller intends to bind is passed as a BASE port; the offset is added here.
claim_port_block(){
  local lockdir="/tmp/gambit_ports_$(id -u)" bases=("$@") off ok p start i lk owner stale
  mkdir -p "$lockdir" 2>/dev/null || true
  # ${SLURM_ARRAY_JOB_ID:-} deliberately unused: array tasks of one submission must not all
  # start at the same block, and SLURM_JOB_ID is distinct per task.
  start=$(( ${SLURM_JOB_ID:-$$} % 10 ))
  for i in 0 1 2 3 4 5 6 7 8 9; do
      off=$(( ((start + i) % 10) * 100 ))
      [ -n "${GAMBIT_PORT_OFFSET:-}" ] && off="$GAMBIT_PORT_OFFSET"
      ok=1
      for p in "${bases[@]}"; do port_free $((p + off)) || { ok=0; break; }; done
      if [ "$ok" = 1 ]; then
          # mkdir is the atomic half: two jobs that probe the same free block in the same
          # second both see it free, and only one of them creates the directory.
          lk="${lockdir}/off_${off}"
          if ! mkdir "${lockdir}/off_${off}" 2>/dev/null; then
              # A surviving lock is reclaimed only when the job it names has ended. The EXIT
              # trap cannot release a lock for a job that was SIGKILLed or OOM-killed, and
              # before this every such leftover reserved its block until /tmp was wiped: ten of
              # them and every later job on the node died with "no free port block".
              ok=0
              owner="$(cat "$lk/job" 2>/dev/null)"
              if _lock_owner_gone "$owner"; then
                  # rename is atomic, so two jobs reclaiming the same leftover cannot both win.
                  # If what got moved is no longer the lock just judged dead, a live claim landed
                  # in between: hand it back untouched.
                  # Named by pid too: claimers of one job id must not share, and delete, one another's.
                  stale="${lk}.stale.${SLURM_JOB_ID:-pid}.$$"
                  rm -rf "$stale"
                  if mv -T "$lk" "$stale" 2>/dev/null; then
                      if [ "$(cat "$stale/job" 2>/dev/null)" = "$owner" ]; then
                          rm -rf "$stale"; mkdir "$lk" 2>/dev/null && ok=1
                      else
                          mv -T "$stale" "$lk" 2>/dev/null
                      fi
                  fi
              fi
          fi
      fi
      # A failed write means the directory was taken from under us; that block is not ours.
      if [ "$ok" = 1 ] && _lock_owner_id > "${lockdir}/off_${off}/job" 2>/dev/null; then
          PORT_LOCK="${lockdir}/off_${off}"
          PORT_OFFSET="$off"
          return 0
      fi
      # An explicitly requested offset is a request for THAT block, not a starting point.
      [ -n "${GAMBIT_PORT_OFFSET:-}" ] && return 1
  done
  return 1; }

release_port_block(){ [ -n "${PORT_LOCK:-}" ] && rm -rf "$PORT_LOCK"; PORT_LOCK=""; return 0; }
