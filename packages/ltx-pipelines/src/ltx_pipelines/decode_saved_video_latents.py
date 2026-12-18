# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
"""Decode previously saved post-denoising video latents in a VAE-only process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from ltx_core.model.video_vae import (
    TemporalTilingConfig,
    TilingConfig,
    decode_video as vae_decode_video,
    get_video_chunks_number,
)
from ltx_pipelines.latent_artifacts import load_latent_bundle
from ltx_pipelines.utils import ModelLedger, cleanup_memory
from ltx_pipelines.utils.media_io import encode_video


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def _prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _build_tiling_config(args: argparse.Namespace) -> TilingConfig | None:
    if args.decode_mode == "full":
        return None
    if args.tile_overlap_frames >= args.tile_size_frames:
        raise ValueError("--tile-overlap-frames must be smaller than --tile-size-frames")
    return TilingConfig(
        temporal_config=TemporalTilingConfig(
            tile_size_in_frames=args.tile_size_frames,
            tile_overlap_in_frames=args.tile_overlap_frames,
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--prompt", required=True, help="The same CSV used for latent generation")
    parser.add_argument("--latent-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--decode-mode", choices=("tiled", "full"), required=True)
    parser.add_argument("--tile-size-frames", type=int, default=64)
    parser.add_argument("--tile-overlap-frames", type=int, default=24)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--allow-oom",
        action="store_true",
        help="Record per-sample CUDA OOM and continue; intended for optional comparison modes",
    )
    parser.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip SHA256 verification of latent/audio inputs",
    )
    args = parser.parse_args()
    if args.gpu_id < 0 or args.gpu_id >= args.num_gpus:
        parser.error("--gpu-id must be in [0, --num-gpus)")
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


@torch.inference_mode()
def main() -> None:
    args = _parse_args()
    tiling_config = _build_tiling_config(args)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for VAE decoding")

    dataframe = pd.read_csv(args.prompt).fillna("")
    if "id" not in dataframe.columns or "text_prompt" not in dataframe.columns:
        raise ValueError("CSV must have 'id' and 'text_prompt' columns")
    stop_index = None if args.limit is None else args.start_index + args.limit
    dataframe = dataframe.iloc[args.start_index:stop_index].reset_index(drop=True)
    indices = [index for index in range(len(dataframe)) if index % args.num_gpus == args.gpu_id]

    output_root = Path(args.output_path)
    output_root.mkdir(parents=True, exist_ok=True)
    status_root = output_root / "status"
    status_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[GPU {args.gpu_id}] VAE-only decode mode={args.decode_mode} "
        f"samples={len(indices)} tiling={tiling_config is not None}"
    )
    ledger = ModelLedger(
        dtype=torch.bfloat16,
        device=device,
        checkpoint_path=args.checkpoint_path,
    )
    decoder = ledger.video_decoder()

    for index in indices:
        row = dataframe.iloc[index]
        sample_id = str(row["id"])
        prompt = str(row["text_prompt"])
        output_path = output_root / f"{sample_id}.mp4"
        status_path = status_root / f"{sample_id}.json"
        if output_path.is_file() and status_path.is_file():
            existing_status = json.loads(status_path.read_text(encoding="utf-8"))
            if existing_status.get("outcome") == "completed":
                print(f"[GPU {args.gpu_id}] skip completed {sample_id}")
                continue

        started_at = time.time()
        video_latent, audio, manifest = load_latent_bundle(
            args.latent_root,
            sample_id,
            verify_hashes=not args.no_verify_hashes,
        )
        metadata = manifest["metadata"]
        if metadata.get("prompt_sha256") != _prompt_sha256(prompt):
            raise ValueError(f"Prompt hash mismatch for {sample_id}")

        num_frames = int(metadata["num_frames"])
        frame_rate = float(metadata["frame_rate"])
        seed = int(metadata["seed"])
        expected_latent_frames = (num_frames - 1) // 8 + 1
        if video_latent.shape[2] != expected_latent_frames:
            raise ValueError(
                f"Latent frame mismatch for {sample_id}: expected {expected_latent_frames}, "
                f"got {video_latent.shape[2]}"
            )

        temporary_output = output_path.with_name(f".{sample_id}.partial.mp4")
        temporary_output.unlink(missing_ok=True)
        try:
            generator = torch.Generator(device=device).manual_seed(seed)
            decoded_video = vae_decode_video(
                video_latent.to(device=device, dtype=torch.bfloat16),
                decoder,
                tiling_config=tiling_config,
                generator=generator,
            )
            encode_video(
                video=decoded_video,
                fps=int(frame_rate),
                audio=audio,
                output_path=str(temporary_output),
                video_chunks_number=get_video_chunks_number(num_frames, tiling_config),
            )
            os.replace(temporary_output, output_path)
            status = {
                "sample_id": sample_id,
                "outcome": "completed",
                "decode_mode": args.decode_mode,
                "tile_size_frames": None if tiling_config is None else args.tile_size_frames,
                "tile_overlap_frames": None if tiling_config is None else args.tile_overlap_frames,
                "checkpoint_path": args.checkpoint_path,
                "latent_sha256": manifest["video_latent"]["sha256"],
                "elapsed_seconds": round(time.time() - started_at, 3),
                "output_path": str(output_path),
            }
            _atomic_save_json(status_path, status)
            print(f"[GPU {args.gpu_id}] decoded {sample_id} -> {output_path}")
        except torch.cuda.OutOfMemoryError as error:
            temporary_output.unlink(missing_ok=True)
            if not args.allow_oom:
                raise
            _atomic_save_json(
                status_path,
                {
                    "sample_id": sample_id,
                    "outcome": "cuda_oom",
                    "decode_mode": args.decode_mode,
                    "checkpoint_path": args.checkpoint_path,
                    "latent_sha256": manifest["video_latent"]["sha256"],
                    "elapsed_seconds": round(time.time() - started_at, 3),
                    "error": str(error)[:1000],
                },
            )
            print(f"[GPU {args.gpu_id}] full decode OOM for {sample_id}; recorded and continuing")
        finally:
            del video_latent, audio
            cleanup_memory()


if __name__ == "__main__":
    main()
