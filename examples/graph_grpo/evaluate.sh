#!/usr/bin/env bash
# The submission's eval_command: score one model on the held-out graph-search splits, and optionally MMLU-Pro.
# The judges run it on the base model and on ours, with 3 seeds:
#
#   bash evaluate.sh MODEL [SEED]                         # base model
#   ADAPTER=<adapter path or HF id> bash evaluate.sh MODEL [SEED]   # base model plus our LoRA adapter
#
# MODEL is a Hugging Face id or local path. Without BASE_URL the script starts a vLLM server for it (with ADAPTER,
# the server loads the adapter as "trained") and stops it at the end. With BASE_URL set, no server is started and
# MODEL is the name that endpoint serves: a server you started yourself, or a hosted API with OPENAI_API_KEY set,
# which only calibrates difficulty (it serves the model differently from our server).
#
# Settings (environment variables, defaults in brackets):
#   HALO_SRC         Halo checkout on the competition branch [required]
#   PY               Python with Halo's dependencies [python]
#   SERVE_ARGS       the model's vLLM flags: tool-call parser, reasoning parser, chat template. Copy them from the
#                    header of the model's Halo recipe [--enable-auto-tool-choice --tool-call-parser hermes]
#   TRAINING_CONFIG  grade under the training run's rollout settings: template, sampling, token caps [none]
#   TEMPERATURE      sampling temperature when no TRAINING_CONFIG is given [1.0]; MAX_TOKENS [Halo's default]
#   DATA_DIR [data/v2]   SPLITS [test test_long]   SAMPLES (episodes per question) [4]
#   GENERAL          1 to also score GENERAL_DATA, made by prepare_general.py [0]
#   GENERAL_DATA     [data/general/mmlu_pro.jsonl]
#   OUT              results folder [results/eval/<model>/seed<SEED>]
#   PORT [8000]   SERVER_WAIT (seconds to wait for the server) [1800]   MAX_LORA_RANK [64]
#
# Prints and writes $OUT/metrics.json (metrics.py). The headline is `supported` on the test split.
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${1:?usage: [ADAPTER=...] bash evaluate.sh MODEL [SEED]}
SEED=${2:-0}
: "${HALO_SRC:?set HALO_SRC to a Halo checkout on the competition branch}"
export HALO_SRC PYTHONPATH="$HALO_SRC:$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=${PY:-python}
SERVE_ARGS=${SERVE_ARGS:---enable-auto-tool-choice --tool-call-parser hermes}
DATA_DIR=${DATA_DIR:-data/v2}
SPLITS=${SPLITS:-test test_long}
SAMPLES=${SAMPLES:-4}
PORT=${PORT:-8000}
LABEL=$(basename "${ADAPTER:-$MODEL}" | tr -c 'A-Za-z0-9._\n-' '_')
OUT=${OUT:-results/eval/$LABEL/seed$SEED}
mkdir -p "$OUT"
export OPENAI_API_KEY=${OPENAI_API_KEY:-none}

NAME=$MODEL
if [[ -z "${BASE_URL:-}" ]]; then
  LORA=()
  if [[ -n "${ADAPTER:-}" ]]; then
    LORA=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-64}" --lora-modules "trained=$ADAPTER")
    NAME=trained
  fi
  # shellcheck disable=SC2086  # SERVE_ARGS is a list of flags
  vllm serve "$MODEL" --port "$PORT" --seed "$SEED" $SERVE_ARGS ${LORA[@]+"${LORA[@]}"} > "$OUT/server.log" 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
  for ((waited = 0; ; waited += 5)); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
    kill -0 $SERVER 2>/dev/null || { tail -20 "$OUT/server.log"; echo "vLLM exited; see $OUT/server.log" >&2; exit 1; }
    ((waited < ${SERVER_WAIT:-1800})) || { echo "vLLM not healthy after ${SERVER_WAIT:-1800}s" >&2; exit 1; }
    sleep 5
  done
  BASE_URL=http://127.0.0.1:$PORT/v1
fi

# Halo 1.3.0 on the competition branch seeds every request with --seed; older checkouts lack the flag.
SEEDING=()
HELP=$($PY eval.py --help 2>/dev/null || true)
[[ "$HELP" == *"--seed"* ]] && SEEDING=(--seed "$SEED")
SAMPLING=(--temperature "${TEMPERATURE:-1.0}")
[[ -n "${TRAINING_CONFIG:-}" ]] && SAMPLING=(--training_config "$TRAINING_CONFIG")
[[ -n "${MAX_TOKENS:-}" ]] && SAMPLING+=(--max_tokens "$MAX_TOKENS")
COMMON=(--base_url "$BASE_URL" --model "$NAME" --num_examples 0 ${SEEDING[@]+"${SEEDING[@]}"})

for split in $SPLITS; do
  # One folder per split: Halo names trajectory files by model and loader split, not by dataset file.
  $PY eval.py --env_type graph_search --dataset "$DATA_DIR/$split.jsonl" \
    --context_fields graph start relations valid_endpoints date budget --group_by hops --max_turns 8 \
    --num_samples "$SAMPLES" "${SAMPLING[@]}" "${COMMON[@]}" --trajectory_dir "$OUT/$split" > "$OUT/$split.log" 2>&1 \
    || { tail -20 "$OUT/$split.log"; echo "eval failed on $split; see $OUT/$split.log" >&2; exit 1; }
  grep -E "^(overall|graph_search on)" "$OUT/$split.log" || true
done

if [[ "${GENERAL:-0}" == 1 ]]; then
  # The general check runs outside the graph task's training config, with the same sampling for both models.
  $PY eval.py --env_type exam_qa --dataset "${GENERAL_DATA:-data/general/mmlu_pro.jsonl}" --context_fields choices --group_by category \
    --num_samples 1 --temperature "${TEMPERATURE:-1.0}" ${MAX_TOKENS:+--max_tokens "$MAX_TOKENS"} "${COMMON[@]}" \
    --trajectory_dir "$OUT/general" > "$OUT/general.log" 2>&1 \
    || { tail -20 "$OUT/general.log"; echo "eval failed on the general check; see $OUT/general.log" >&2; exit 1; }
  grep -E "^overall" "$OUT/general.log" || true
fi

$PY metrics.py "$OUT"/*/*.jsonl --json "$OUT/metrics.json"
echo "model=$NAME base=$MODEL adapter=${ADAPTER:-none} seed=$SEED data=$DATA_DIR samples=$SAMPLES -> $OUT/metrics.json"
