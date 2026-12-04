#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 llama|llama-baseline INSTALL_DIR FIRST_GGUF API_KEY_FILE [VISION_GGUF]"
  echo "       $0 freetoken INSTALL_DIR FIRST_GGUF API_KEY_FILE MTP_GGUF"
  echo "       $0 freetoken-fused INSTALL_DIR FIRST_GGUF API_KEY_FILE MTP_GGUF VISION_GGUF"
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 4 )); then usage >&2; exit 2; fi
engine=$1
install_dir=$(realpath -- "$2")
model=$(realpath -- "$3")
key_file=$(realpath -- "$4")
[[ -r $model && -s $key_file ]] || { echo "Expected a readable model and a nonempty key file." >&2; exit 1; }
port=${PORT:-8080}

case "$engine" in
  llama|llama-baseline)
    (( $# <= 5 )) || { usage >&2; exit 2; }
    bin="$install_dir/llama-b12973"
    cuda="$install_dir/cudart-llama-b12973-bin-ubuntu-cuda-12.8-x64"
    export LD_LIBRARY_PATH="$bin:$cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    vision=()
    if (( $# == 5 )); then vision=(--mmproj "$(realpath -- "$5")" --no-mmproj-offload); fi
    speculation=()
    if [[ $engine == llama ]]; then speculation=(--spec-type draft-mtp --spec-draft-n-max 3); fi
    exec "$bin/llama-server" -m "$model" --host 127.0.0.1 --port "$port" \
      --api-key-file "$key_file" --alias qwen4-35b-a3b --ctx-size "${CTX_SIZE:-57344}" \
      --parallel 1 --flash-attn on -ctk q8_0 -ctv q8_0 --lazy-mode on --cache-ram 1024 \
      --threads "${CPU_THREADS:-4}" --fit on --fit-target 640 --batch-size 512 --ubatch-size 128 \
      "${speculation[@]}" --jinja --metrics --offline --no-webui "${vision[@]}"
    ;;
  freetoken|freetoken-fused)
    case "$engine:$#" in freetoken:5|freetoken-fused:6) ;; *) usage >&2; exit 2 ;; esac
    steps=${MTP_STEPS:-3}
    [[ $steps =~ ^(0|[1-9][0-9]*)$ ]] || { echo "MTP_STEPS must be a nonnegative integer." >&2; exit 2; }
    speculation=()
    if [[ $steps != 0 ]]; then
      draft=$(realpath -- "$5")
      [[ -r $draft ]] || { echo "Expected a readable MTP GGUF." >&2; exit 1; }
      speculation=(--speculative-algorithm mtp --speculative-num-steps "$steps" --speculative-draft-model-path "$draft")
    fi
    IFS= read -r FREETOKEN_API_KEY < "$key_file" || [[ -n ${FREETOKEN_API_KEY:-} ]]
    [[ -n ${FREETOKEN_API_KEY:-} ]] || { echo "The first key-file line must contain a key." >&2; exit 1; }
    export FREETOKEN_API_KEY
    export FREETOKEN_QWEN4_MTP_HIDDEN_RMS=full
    export PYTHONPATH="$install_dir/freetoken-src/python"
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export PATH="$install_dir/venv/bin:$CUDA_HOME/bin:$PATH"
    export XDG_CACHE_HOME="$install_dir/cache" TMPDIR="$install_dir/tmp" HF_HUB_OFFLINE=1
    export TRITON_CACHE_DIR="$install_dir/cache/triton" CUDA_CACHE_PATH="$install_dir/cache/cuda"
    export FLASHINFER_WORKSPACE_BASE="$install_dir/cache/flashinfer-work"
    ctx=${CTX_SIZE:-8192}
    chunk=${PREFILL_CHUNK:-256}
    model_flags=(--moe-strategy offload --text-model-only --memory-ratio 0.87)
    if [[ $engine == freetoken-fused ]]; then
      ctx=${CTX_SIZE:-57344}
      chunk=${PREFILL_CHUNK:-1024}
      projector=$(realpath -- "$6")
      [[ -r $projector ]] || { echo "Expected a readable vision GGUF." >&2; exit 1; }
      model_flags=(--moe-strategy fused --mmproj "$projector" --mm-encoder-weights host --memory-ratio 0.91)
    fi
    [[ $ctx =~ ^[1-9][0-9]*$ && $chunk =~ ^[1-9][0-9]*$ ]] && (( chunk <= ctx )) || {
      echo "CTX_SIZE and PREFILL_CHUNK must be positive integers, with the chunk at most the context size." >&2
      exit 2
    }
    exec "$install_dir/venv/bin/ft" serve --model "$model" --served-model-name qwen4-35b-a3b \
      --host 127.0.0.1 --port "$port" --max-seq-len-override "$ctx" --num-tokens "$ctx" \
      --max-running-requests 1 --max-prefill-length "$chunk" "${model_flags[@]}" \
      --ple-backend disk --cuda-graph-max-bs 1 \
      "${speculation[@]}" \
      --enable-cache-report --enable-timings-report
    ;;
  *) usage >&2; exit 2 ;;
esac
