#!/usr/bin/env bash
# Commands of the six runs, as registered in ../REGISTRATION.md.
#
#   bash run.sh prepare | a | bc | score | d | e | f
#
# Run from the root of a clone of this repository. Settings by environment:
#   PYTHON       interpreter with this package's requirements (default python)
#   COMPANION    clone of thummd/continuous-time-causal-pfn at f55b078
#   CHECKPOINTS  folder with the public checkpoints as seed0.pt to seed4.pt
#   WORK         folder for intermediate files (default ./review_runs_work)
#   GPUS         devices for run A and for the model of run D (default "0")
#   SHARDS       processes of the TabPFN run, spread over the devices (default 4)
#   WORKERS      processes of the CPU runs (default 4)
#   DEVICE       torch device of the model of run D (default cuda:0)
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
OUT=$ROOT/results/reference/review_runs_2026-12
S=$OUT/scripts
PY=${PYTHON:-python}
WORK=${WORK:-$ROOT/review_runs_work}
read -ra GPU <<< "${GPUS:-0}"
SHARDS=${SHARDS:-4}
WORKERS=${WORKERS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTHONUNBUFFERED=1
mkdir -p "$WORK"
# This package and the study's scripts. The companion package has the same import
# name, so the stages that need it get a path of their own.
OURS=$ROOT/src:$ROOT/results/reference/detection_power_2026-10/scripts

case ${1:?name a run} in
prepare) # Suites into the cache, before several processes ask for them at once.
  PYTHONPATH=$OURS "$PY" -c 'from dotime.benchmarks import load_benchmark as f
for n, v in (("dot-Identifiability-v1", "1.2.0"), ("dot-Continuous-v1", "1.0.0"), ("dot-ContinuousIrregular-v1", "1.0.0")): print(n, v, len(list(f(n, version=v))))'
  ;;
a) # TabPFN 2.6 in shards, Chronos-2 in one process per device.
  jobs=()
  for ((k = 0; k < SHARDS; k++)); do
    CUDA_VISIBLE_DEVICES=${GPU[k % ${#GPU[@]}]} PYTHONPATH=$OURS "$PY" "$S/predict_foundation.py" \
      --model tabpfn --shard "$k" --num-shards "$SHARDS" --work "$WORK" > "$WORK/tabpfn_$k.log" 2>&1 &
    jobs+=($!)
  done
  for ((k = 0; k < ${#GPU[@]}; k++)); do
    CUDA_VISIBLE_DEVICES=${GPU[k]} PYTHONPATH=$OURS "$PY" "$S/predict_foundation.py" \
      --model chronos --shard "$k" --num-shards "${#GPU[@]}" --work "$WORK" > "$WORK/chronos_$k.log" 2>&1 &
    jobs+=($!)
  done
  # A bare "wait" returns zero even if a job failed. One wait per job does not.
  for job in "${jobs[@]}"; do wait "$job"; done
  PYTHONPATH=$OURS "$PY" "$S/predict_foundation.py" --model tabpfn --merge --num-shards "$SHARDS" --work "$WORK"
  PYTHONPATH=$OURS "$PY" "$S/predict_foundation.py" --model chronos --merge --num-shards "${#GPU[@]}" --work "$WORK"
  ;;
bc) PYTHONPATH=$OURS "$PY" "$S/predict_adjustment.py" --workers "$WORKERS" ;;
score) PYTHONPATH=$OURS "$PY" "$S/score_identifiability.py" ;;
d)
  jobs=()
  for k in 0 1 2 3 4; do
    PYTHONPATH=$COMPANION "$PY" "$S/transfer_synthetic.py" gate --work "$WORK" \
      --companion "$COMPANION" --checkpoints "$CHECKPOINTS" --seed "$k" > "$WORK/gate_$k.log" 2>&1 &
    jobs+=($!)
  done
  PYTHONPATH=$OURS "$PY" "$S/transfer_synthetic.py" export --work "$WORK"
  PYTHONPATH=$COMPANION "$PY" "$S/transfer_synthetic.py" own-prior --work "$WORK" --workers "$WORKERS"
  # A checkpoint that fails its gate stops the run here.
  for job in "${jobs[@]}"; do wait "$job"; done
  CUDA_VISIBLE_DEVICES=${GPU[0]} PYTHONPATH=$COMPANION "$PY" "$S/transfer_synthetic.py" predict \
    --work "$WORK" --companion "$COMPANION" --checkpoints "$CHECKPOINTS" --device "${DEVICE:-cuda:0}"
  PYTHONPATH=$OURS "$PY" "$S/transfer_synthetic.py" score --work "$WORK"
  ;;
e) PYTHONPATH=$COMPANION "$PY" "$S/warfarin_scale.py" --companion "$COMPANION" --checkpoints "$CHECKPOINTS" ;;
f) PYTHONPATH=$OURS "$PY" "$S/step_size.py" --workers "$WORKERS" ;;
*) echo "unknown run $1" >&2; exit 2 ;;
esac
