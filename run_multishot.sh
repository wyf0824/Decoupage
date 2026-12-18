#!/usr/bin/env bash
set -Eeuo pipefail
if (($# != 3)); then
  echo "Usage: bash run_15s.sh INPUT.csv NEW_OUTPUT_DIR (or run_60s.sh)" >&2
  exit 2
fi
duration=$1
prompt_csv=$2
output_root=$3
release_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_root=$release_root
python_bin=${PYTHON_BIN:-python3}
base=${BASE_CHECKPOINT:-$release_root/checkpoints/ltx-2.3-22b-dev.safetensors}
gemma=${GEMMA_ROOT:-$release_root/checkpoints/gemma}
case "$duration" in
  15)
    frames=241
    route=${ROUTE:-nullkv}
    lora=${LORA_PATH:-$release_root/checkpoints/decoupage-15s-step6000.safetensors}
    ;;
  60)
    frames=961
    route=${ROUTE:-native}
    lora=${LORA_PATH:-$release_root/checkpoints/decoupage-60s-step3100.safetensors}
    ;;
  *) echo "Duration must be 15 or 60" >&2; exit 2 ;;
esac
for path in "$prompt_csv" "$base" "$lora"; do
  [[ -f "$path" ]] || { echo "Missing file: $path" >&2; exit 2; }
done
[[ -d "$gemma" ]] || { echo "Missing Gemma directory: $gemma" >&2; exit 2; }
[[ ! -e "$output_root" ]] || { echo "Use a new output directory: $output_root" >&2; exit 2; }
"$python_bin" "$release_root/scripts/validate_inputs.py" "$prompt_csv" "$duration" "$route"
export PYTHONPATH=$source_root/packages/ltx-trainer/src:$source_root/packages/ltx-pipelines/src:$source_root/packages/ltx-core/src
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export LTX_PRODUCER_GIT_COMMIT="$(git -C "$release_root" rev-parse HEAD 2>/dev/null || printf unknown)"
module=ltx_pipelines.tiv_multi_csv_v4_audio_sparse_self_cross
route_args=(--num-gpus 1 --gpu-id 0)
case "$route" in
  native) ;;
  nullkv)
    module=ltx_pipelines.tiv_multi_csv_v4_audio_dual_audio_latent_null
    route_args+=(--use-video-av-visible-speech-conditioning
      --visible-speech-a2v-null-kv-route
      --visible-speech-counterfactual-route-start-step 0
      --visible-speech-counterfactual-route-ramp-steps 0
      --visible-speech-counterfactual-route-lambda 1 --max-audio-speakers 4)
    if [[ "$duration" == 60 ]]; then
      route_args+=(--use-audio-av-speaker-conditioning --use-video-av-visible-role-set-conditioning)
    fi
    ;;
  *) echo "ROUTE must be native or nullkv" >&2; exit 2 ;;
esac
schedule_args=(--cross-attn-mask-schedule constant)
latent_args=(--output-path "$output_root/videos")
if [[ "$duration" == 60 ]]; then
  schedule_args=(--cross-attn-mask-schedule early-audio-mask-late-full
    --cross-attn-mask-switch-ratio 0.8666666666666667 --cross-attn-mask-value -10000)
  latent_args+=(--save-latents-only --latent-output-path "$output_root")
fi
"$python_bin" -m "$module" \
  --checkpoint-path "$base" --gemma-root "$gemma" --prompt "$prompt_csv" --lora "$lora" 1.0   \
  --seed "${SEED:-42}"   --height 480 --width 832 --num-frames "$frames" --frame-rate 16   --num-inference-steps "${STEPS:-30}"   \
  --video-cfg-guidance-scale 4 --video-stg-guidance-scale 1 --video-stg-blocks 29   \
  --audio-cfg-guidance-scale 4 --audio-stg-guidance-scale 1 --audio-stg-blocks 29   \
  --a2v-guidance-scale 1 --v2a-guidance-scale 1   \
  --no-sparse-self-attention --no-av-mask-cross-attention --no-skip-av-cross-attention   \
  --av-cross-attn-mask-schedule constant --audio-self-attn-mask-schedule constant \
  "${schedule_args[@]}" "${route_args[@]}" "${latent_args[@]}"
if [[ "$duration" == 60 ]]; then
  "$python_bin" -m ltx_pipelines.decode_saved_video_latents \
    --checkpoint-path "$base" --prompt "$prompt_csv" \
    --latent-root "$output_root" --output-path "$output_root/videos" \
    --decode-mode tiled --tile-size-frames 64 --tile-overlap-frames 24 \
    --num-gpus 1 --gpu-id 0
fi
