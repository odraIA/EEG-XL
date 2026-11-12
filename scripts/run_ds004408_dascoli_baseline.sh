#!/usr/bin/env bash
set -Eeuo pipefail

# Train the supervised model of d'Ascoli et al. on ds004408 under the
# protocol-matched setup (same data, split, targets, metric and result layout
# as scripts/run_ds004408_protocol_blocks.py), one seed after another.
#
# Results go to results/ds004408_protocol_matched/<RUN_ID>/runs/A/dascoli_supervised/...
# so scripts/aggregate_ds004408_protocol.py picks them up as one more condition.
# Use the RUN_ID of the protocol-matched run to compare against.
#
# The script first waits until no protocol-matched training is running (the
# launcher process and its ds004408pm_* containers) and the GPU has enough free
# memory. It then runs in the foreground until every seed has finished. Seeds
# whose results already exist are skipped, so it can be re-run to resume.
#
#   RUN_ID=20261006 GPU=0 bash scripts/run_ds004408_dascoli_baseline.sh
#   RUN_ID=20261006 GPU=0 bash scripts/run_ds004408_dascoli_baseline.sh 42 43 44
#   RUN_ID=20261006 GPU=0 SMOKE=1 bash scripts/run_ds004408_dascoli_baseline.sh
#
# SMOKE=1 runs one epoch on 1% of the training data for seed 42 and writes to
# the "smoke" block. WAIT_FOR_TRAINING=0 starts immediately.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_ID="${RUN_ID:?Set RUN_ID to the protocol-matched run to compare against}"
GPU="${GPU:-0}"
SEEDS="${SEEDS:-42 43 44 45 46}"
if (($# > 0)); then
  SEEDS="$*"
fi
BLOCK="${BLOCK:-A}"
LABEL="${LABEL:-dascoli_supervised}"
TRAIN_PCT="${TRAIN_PCT:-1}"
NUM_WORKERS="${NUM_WORKERS:-6}"
OMP_NUM_THREADS_PER_JOB="${OMP_NUM_THREADS_PER_JOB:-4}"
SMOKE="${SMOKE:-0}"

WAIT_FOR_TRAINING="${WAIT_FOR_TRAINING:-1}"
WAIT_PROCESS_PATTERN="${WAIT_PROCESS_PATTERN:-run_ds004408_protocol_blocks.py}"
WAIT_CONTAINER_PATTERN="${WAIT_CONTAINER_PATTERN:-^ds004408pm_}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-60}"
MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"

# The transformer of the baseline comes from x-transformers, which is not in
# the image. It is installed into the container at the start of each run.
XTRANSFORMERS_SPEC="${XTRANSFORMERS_SPEC:-x-transformers>=1.30,<2}"

DATA_ROOT="${DATA_ROOT:-./datasets/OpenNeuroEEG_ds004408}"
CACHE_DIR="${CACHE_DIR:-./data/cache/ds004408_word_aligned_v3}"
CACHE_VERSION="${CACHE_VERSION:-ds004408_word_aligned_v3}"
MEGXL_ARCH_CHECKPOINT="${MEGXL_ARCH_CHECKPOINT:-./checkpoints/baseline/meg-xl-med.ckpt}"
BIOCODEC_CHECKPOINT="${BIOCODEC_CHECKPOINT:-./brainstorm/neuro_tokenizers/biocodec_ckpt.pt}"
SERVICE="${SERVICE:-eval_eeg_listening}"

EXTRA_OVERRIDES=()
if [[ "$SMOKE" == "1" ]]; then
  BLOCK="smoke"
  SEEDS="42"
  TRAIN_PCT="0.01"
  EXTRA_OVERRIDES+=("training.num_epochs=1")
fi

RESULTS_ROOT="./results/ds004408_protocol_matched/$RUN_ID"
CHECKPOINT_ROOT="./checkpoints/word_classification_ds004408_protocol/$RUN_ID"
HYDRA_ROOT="./logs/hydra/ds004408_protocol/$RUN_ID"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

training_running() {
  if pgrep -f "$WAIT_PROCESS_PATTERN" >/dev/null 2>&1; then
    return 0
  fi
  if docker ps --format '{{.Names}}' | grep -Eq "$WAIT_CONTAINER_PATTERN"; then
    return 0
  fi
  return 1
}

free_mib() {
  nvidia-smi -i "$GPU" --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', *' '{print $1 - $2}'
}

wait_for_training() {
  if [[ "$WAIT_FOR_TRAINING" != "1" ]]; then
    return
  fi
  if training_running; then
    log "A protocol-matched training is running; waiting for it to finish."
    while training_running; do
      sleep "$WAIT_POLL_SECONDS"
    done
    log "The running training has finished."
  fi
}

wait_for_memory() {
  local announced=0
  while (( $(free_mib) < MIN_FREE_MIB )); do
    if (( announced == 0 )); then
      log "Waiting for $MIN_FREE_MIB MiB free on GPU $GPU."
      announced=1
    fi
    sleep "$WAIT_POLL_SECONDS"
  done
}

run_seed() {
  local seed="$1"
  local key="$BLOCK/$LABEL/primary/pct$TRAIN_PCT/seed$seed"
  local save_dir="$RESULTS_ROOT/runs/$key"
  local checkpoint_dir="$CHECKPOINT_ROOT/$key"
  local hydra_dir="$HYDRA_ROOT/$key"
  local container="ds004408base_${RUN_ID}_${BLOCK}_${LABEL}_pct${TRAIN_PCT/./p}_s${seed}"

  if [[ -f "$save_dir/final_results.json" && -f "$save_dir/test_predictions.csv.gz" ]]; then
    log "SKIP $key (results exist)"
    return 0
  fi
  mkdir -p "$save_dir" "$checkpoint_dir" "$hydra_dir"
  wait_for_memory

  local overrides=(
    "seed=$seed"
    "model.criss_cross_checkpoint=$MEGXL_ARCH_CHECKPOINT"
    "model.tokenizer_name=biocodec" "model.tokenizer_checkpoint=$BIOCODEC_CHECKPOINT"
    "data.root=$DATA_ROOT" "data.cache_dir=$CACHE_DIR" "data.cache_version=$CACHE_VERSION"
    "data.eeg_sensor_type=eeg" "data.montage_name=biosemi128"
    "data.drop_bad_channels=true"
    "data.drop_pause_markers=true" "data.clitic_handling=merge"
    "data.train_pct=$TRAIN_PCT"
    "data.split_method=hash_rank" "data.split_seed=42"
    "training.num_workers=$NUM_WORKERS"
    "evaluation.retrieval_set_sizes=[50,250]" "evaluation.k=10"
    "evaluation.save_test_predictions=true"
    "logging.experiment_name=$container"
    "logging.save_dir=$save_dir"
    "logging.checkpoint_dir=$checkpoint_dir"
    "hydra.run.dir=$hydra_dir"
    "${EXTRA_OVERRIDES[@]}"
  )

  log "START $key on GPU $GPU"
  local status=0
  EEG_GPU="$GPU" WANDB_MODE=offline docker compose run --rm --no-deps --name "$container" \
    -e "NVIDIA_VISIBLE_DEVICES=$GPU" -e WANDB_MODE=offline \
    -e "OMP_NUM_THREADS=$OMP_NUM_THREADS_PER_JOB" \
    -e EEG_SENSOR_EMBEDDING_TYPE_ID=2 \
    -e "XTRANSFORMERS_SPEC=$XTRANSFORMERS_SPEC" \
    "$SERVICE" bash -lc '
      set -e
      if ! uv run --no-sync python -c "import x_transformers" 2>/dev/null; then
        uv pip install --python /opt/venv/bin/python "$XTRANSFORMERS_SPEC"
      fi
      exec uv run --no-sync python -m scripts.evaluate_ds004408_dascoli_baseline \
        --config-name=ds004408_dascoli_baseline "$@"
    ' _ "${overrides[@]}" >"$save_dir/container.log" 2>&1 || status=$?

  if (( status == 0 )) && [[ -f "$save_dir/final_results.json" && -f "$save_dir/test_predictions.csv.gz" ]]; then
    log "DONE $key"
    return 0
  fi
  log "FAILED $key (exit $status); see $save_dir/container.log"
  return 1
}

wait_for_training

failed=()
for seed in $SEEDS; do
  if ! run_seed "$seed"; then
    failed+=("$seed")
  fi
done

if (( ${#failed[@]} > 0 )); then
  log "Finished with failures; seeds: ${failed[*]}"
  exit 1
fi
log "Finished. All seeds completed: $SEEDS"
