#!/usr/bin/env bash
# Container entrypoint for a submitted reader job on one 8xH200 node.
#
# READERS="qwen internvl" runs both readers at once, each pinned to its own
# 4-GPU half (TP=4), so one node annotates with both open-weight readers.
# Weights come from S3 channels 'qwen' / 'internvl'; inputs from 'data'.
# Output goes to CHECKPOINT_DIR, which SageMaker syncs to S3; resubmitting with
# the same checkpoint prefix resumes (finished uid/reader pairs are skipped).
set -uo pipefail

CHANNEL_ROOT="${CHANNEL_ROOT:-/opt/ml/input/data}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/opt/ml/checkpoints}"
export QWEN_MODEL_DIR="${QWEN_MODEL_DIR:-$CHANNEL_ROOT/qwen}"
export INTERNVL_MODEL_DIR="${INTERNVL_MODEL_DIR:-$CHANNEL_ROOT/internvl}"
export READER_TP="${READER_TP:-4}"
INPUT_JSONL="${INPUT_JSONL:-$CHANNEL_ROOT/data/input.jsonl}"
READERS="${READERS:?set READERS, e.g. 'qwen internvl'}"
LIMIT_ARG=""
[ -n "${LIMIT:-}" ] && LIMIT_ARG="--limit ${LIMIT}"

mkdir -p "$CHECKPOINT_DIR"
cd /opt/app
echo "[entrypoint] readers=($READERS) tp=$READER_TP input=$INPUT_JSONL out=$CHECKPOINT_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
for ch in data qwen internvl; do printf "[entrypoint] channel %-9s " "$ch"; ls "$CHANNEL_ROOT/$ch" 2>/dev/null | head -3 | tr "\n" " "; echo; done

GPU_SETS=("0,1,2,3" "4,5,6,7")
i=0; pids=()
for reader in $READERS; do
  gpus="${GPU_SETS[$i]:?more readers than 4-GPU halves}"
  echo "[entrypoint] start $reader on GPUs $gpus"
  CUDA_VISIBLE_DEVICES="$gpus" VLLM_PORT=$((29500 + i * 100)) \
    python3 -m annotator.cli read --input_path "$INPUT_JSONL" --output_dir "$CHECKPOINT_DIR" \
      --reader "$reader" $LIMIT_ARG > "$CHECKPOINT_DIR/log_$reader.txt" 2>&1 &
  pids+=($!); i=$((i + 1))
done

status=0
for idx in "${!pids[@]}"; do
  if wait "${pids[$idx]}"; then echo "[entrypoint] reader #$idx done"; else echo "[entrypoint] reader #$idx FAILED"; status=1; fi
done
for f in "$CHECKPOINT_DIR"/log_*.txt; do echo "===== tail $f"; tail -n 30 "$f"; done
wc -l "$CHECKPOINT_DIR"/layer2_*.jsonl 2>/dev/null
exit $status
