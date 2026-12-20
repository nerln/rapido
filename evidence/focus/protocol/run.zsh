#!/bin/zsh
# Rapido Focus one-shot wrapper (PLAN.md). Run once, via pesante, from WORK, after
# `lock.py --freeze` and the non-scoring `focus_trial.py --preflight`:
#
#     zsh run.zsh PYTHON REPO DATA CHECKPOINT
#
# Refuses (exit 2, nothing written) unless WORK is frozen and no earlier attempt exists. It then claims
# the single attempt atomically (mkdir WORK/attempt); from there on any error, refusal, signal or
# non-PASS writes WORK/STOP and exits 1, and every later invocation refuses. Steps:
#   1 audit.verify_freeze: all freeze pins, versions, MPS flags, processor  -> verify.log
#   2 REPO/mesh/focus_trial.py --out WORK/results                           -> trial.log, trial.exit
#   3 audit.py once, only if the trial completed (exit 0/1 and verdict.json) -> audit.json, audit.log
# Nothing is deleted or overwritten (no_clobber; trial and audit create their outputs exclusively).
emulate -R zsh
setopt no_unset pipe_fail no_clobber
umask 022

refuse() { print -ru2 -- "REFUSE: $*"; exit 2 }
(( $# == 4 )) || refuse "usage: zsh run.zsh PYTHON REPO DATA CHECKPOINT"
WORK=${0:A:h}
PY=$1 REPO=${2:A} DATA=${3:A} CKPT=${4:A}
[[ ${PWD:A} == $WORK ]] || refuse "run from WORK"
command -v $PY > /dev/null || refuse "PYTHON not found"
[[ -f $WORK/frozen.json && ! -L $WORK/frozen.json ]] || refuse "WORK/frozen.json missing: freeze first"
for f in attempt STOP results trial.exit trial.log verify.log audit.json audit.log; do
  if [[ -e $WORK/$f || -L $WORK/$f ]]; then refuse "WORK/$f exists: one attempt only"; fi
done
mkdir $WORK/attempt 2> /dev/null || refuse "attempt already claimed"

# ---- armed: from here on every failure is STOP, written once, never overwritten
DONE=0
mark() {
  if (( DONE )); then return 0; fi
  DONE=1
  { print -r -- "STOP: $1" > $WORK/STOP } 2> /dev/null || true
  print -ru2 -- "STOP: $1"
}
stop() { mark "$1"; exit 1 }
trap 'stop signal' INT TERM HUP
trap 'mark "unexpected exit"' EXIT
setopt err_exit

export PYTHONPATH="$REPO:$REPO/mesh" PYTHONDONTWRITEBYTECODE=1

"$PY" -c 'import sys, audit; audit.verify_freeze(*sys.argv[1:])' $REPO $DATA $CKPT > $WORK/verify.log 2>&1 \
  || stop "freeze verification failed (verify.log)"

rc=0
"$PY" $REPO/mesh/focus_trial.py --data $DATA --checkpoint $CKPT --letters $WORK/letters343.json \
  --out $WORK/results > $WORK/trial.log 2>&1 || rc=$?
print -r -- $rc > $WORK/trial.exit
(( rc == 0 || rc == 1 )) || stop "trial exit $rc (2 = refused before start; trial.log)"
[[ -f $WORK/results/verdict.json ]] || stop "trial wrote no verdict"

arc=0
"$PY" $WORK/audit.py $REPO $DATA $CKPT > $WORK/audit.log 2>&1 || arc=$?
(( rc == 0 && arc == 0 )) || stop "not PASS (trial exit $rc, audit exit $arc; audit.json)"

DONE=1
print PASS
