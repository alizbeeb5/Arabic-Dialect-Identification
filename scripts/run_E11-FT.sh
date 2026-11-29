#!/usr/bin/env bash
# E11-FT launcher (experiments/specs/E11-FT.md). One GPU per process; no scheduler assumed.
#
#   bash scripts/run_E11-FT.sh draws | features | smoke | preflight | select | choose-lr | report | extend | analyze
#
# Required: RUNS_ROOT (durable output). Every stage except draws, choose-lr and analyze also needs DATA_ROOT.
# Optional: DEVICE (default cuda), CACHE_ROOT (Hugging Face cache), AUDIO_ROOT, CASABLANCA_AUDIO_ROOT,
#           SEEDS, ARMS and LRS (space-separated, to split runs across GPUs), RESUME=1 (continue an
#           interrupted fine-tuning run), E11_REPLICATION_RUN (Ali's E11-replication output folder).
# Completed runs are skipped, so a stage can be re-run after a failure.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-}"
case "$STAGE" in draws|features|smoke|preflight|select|choose-lr|report|extend|analyze) ;;
  *) echo "Usage: $0 draws|features|smoke|preflight|select|choose-lr|report|extend|analyze" >&2; exit 1;; esac
: "${RUNS_ROOT:?Set RUNS_ROOT to durable run storage}"
PYTHON="${PYTHON:-python}"
CONFIG=configs/finetune_kl/E11-FT.json
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
mkdir -p "$RUNS_ROOT/logs" "$RUNS_ROOT/env"

config_value() { "$PYTHON" -c "import json; v=json.load(open('$CONFIG'))$1; print(' '.join(map(str,v)) if isinstance(v,list) else v)"; }
completed() { [[ -f "$1/run_record.json" ]] && "$PYTHON" -c "import json,sys; sys.exit(json.load(open('$1/run_record.json')).get('status')!='completed')"; }

run() {  # run <log-name> <python args...>
  local log="$RUNS_ROOT/logs/$1-$(date -u +%Y%m%dT%H%M%S).log"; shift
  echo "+ $PYTHON -u $*  (log: $log)"
  "$PYTHON" -u "$@" 2>&1 | tee "$log"
}

COMMON=(--config "$CONFIG" --runs-root "$RUNS_ROOT" --device "${DEVICE:-cuda}")
case "$STAGE" in draws|choose-lr|analyze) ;; *)
  : "${DATA_ROOT:?Set DATA_ROOT to the prepared data folder}"
  COMMON+=(--data-root "$DATA_ROOT")
  if [[ -n "${CACHE_ROOT:-}" ]]; then COMMON+=(--cache-root "$CACHE_ROOT"); fi
  if [[ -n "${AUDIO_ROOT:-}" ]]; then COMMON+=(--audio-root "$AUDIO_ROOT"); fi
  if [[ -n "${CASABLANCA_AUDIO_ROOT:-}" ]]; then COMMON+=(--casablanca-audio-root "$CASABLANCA_AUDIO_ROOT"); fi
  # Record the environment once per stage.
  "$PYTHON" -m pip freeze > "$RUNS_ROOT/env/pip-freeze-$STAGE.txt" 2>&1 || true
  "$PYTHON" -m pip check > "$RUNS_ROOT/env/pip-check-$STAGE.txt" 2>&1 || true
  if command -v nvidia-smi >/dev/null; then nvidia-smi > "$RUNS_ROOT/env/nvidia-smi-$STAGE.txt" 2>&1 || true; fi
  git rev-parse HEAD > "$RUNS_ROOT/env/commit-$STAGE.txt";;
esac
EXTRA=()
if [[ "${RESUME:-0}" == 1 ]]; then EXTRA+=(--resume); fi
REPL=()
if [[ -n "${E11_REPLICATION_RUN:-}" ]]; then REPL+=(--replication-run "$E11_REPLICATION_RUN"); fi

case "$STAGE" in
  draws)
    run draws -m src.experiments.finetune_kl draws --config "$CONFIG" ${REPL[@]+"${REPL[@]}"} ;;
  features)
    SEED_ARGS=()
    if [[ -n "${SEEDS:-}" ]]; then SEED_ARGS+=(--seeds $SEEDS); fi
    run features -m src.experiments.finetune_kl features "${COMMON[@]}" ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} ;;
  smoke)
    run smoke -m src.experiments.finetune_kl smoke "${COMMON[@]}" ;;
  preflight)
    run preflight -m src.experiments.finetune_kl preflight "${COMMON[@]}" ;;
  select)
    SEED="$(config_value "['seeds']['selection']")"
    for LR in ${LRS:-$(config_value "['encoder_lr_grid']")}; do
      TAG="$("$PYTHON" -c "print(f'{float(\"$LR\"):g}')")"  # same spelling as the run folder (3e-5 -> 3e-05)
      if completed "$RUNS_ROOT/select/FT-0_seed${SEED}_lr${TAG}"; then echo "skip completed FT-0 lr $LR"; continue; fi
      run "select-FT-0-lr$LR" -m src.experiments.finetune_kl train "${COMMON[@]}" --arm FT-0 --seed "$SEED" \
        --stage select --encoder-lr "$LR" --eval dev ${EXTRA[@]+"${EXTRA[@]}"}
    done
    if [[ -z "${LRS:-}" ]]; then
      run choose-lr -m src.experiments.finetune_kl choose-lr --config "$CONFIG" --runs-root "$RUNS_ROOT"
    fi ;;
  choose-lr)
    run choose-lr -m src.experiments.finetune_kl choose-lr --config "$CONFIG" --runs-root "$RUNS_ROOT" ;;
  report|extend)
    KEY=report; if [[ "$STAGE" == extend ]]; then KEY=extension; fi
    for SEED in ${SEEDS:-$(config_value "['seeds']['$KEY']")}; do
      for ARM in ${ARMS:-FRZ-0 FRZ-KL REF-L20-0 REF-L20-KL FT-0 FT-KL}; do
        if completed "$RUNS_ROOT/$STAGE/${ARM}_seed${SEED}"; then echo "skip completed $ARM seed $SEED"; continue; fi
        LR_ARGS=()
        if [[ "$ARM" == FT-* ]]; then
          [[ -f "$RUNS_ROOT/selection.json" ]] || { echo "Run the select stage before fine-tuned arms" >&2; exit 1; }
          LR_ARGS+=(--selection "$RUNS_ROOT/selection.json")
        fi
        run "$STAGE-$ARM-seed$SEED" -m src.experiments.finetune_kl train "${COMMON[@]}" --arm "$ARM" \
          --seed "$SEED" --stage "$STAGE" --eval dev,casablanca_validation \
          ${LR_ARGS[@]+"${LR_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"}
      done
    done ;;
  analyze)
    run analyze -m src.analysis.paired_bootstrap --config "$CONFIG" --runs "$RUNS_ROOT" --out results/E11-FT \
      ${REPL[@]+"${REPL[@]}"} ;;
esac
