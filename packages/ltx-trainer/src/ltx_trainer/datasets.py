# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import json
from pathlib import Path
from typing import Literal

import torch
from einops import rearrange
from torch import Tensor
from torch.utils.data import Dataset

from ltx_trainer import logger
from ltx_trainer.segmented_embeddings import SegmentedEmbeddingLoader
from ltx_trainer.visible_speaker_conditioning import (
    load_visible_role_index,
    resolve_visible_roles,
)

# Constants for precomputed data directories
PRECOMPUTED_DIR_NAME = ".precomputed"


class DummyDataset(Dataset):
    """Produce random latents and prompt embeddings. For minimal demonstration and benchmarking purposes"""

    def __init__(
        self,
        width: int = 1024,
        height: int = 1024,
        num_frames: int = 25,
        fps: int = 24,
        dataset_length: int = 200,
        latent_dim: int = 128,
        latent_spatial_compression_ratio: int = 32,
        latent_temporal_compression_ratio: int = 8,
        prompt_embed_dim: int = 4096,
        prompt_sequence_length: int = 256,
    ) -> None:
        if width % 32 != 0:
            raise ValueError(f"Width must be divisible by 32, got {width=}")

        if height % 32 != 0:
            raise ValueError(f"Height must be divisible by 32, got {height=}")

        if num_frames % 8 != 1:
            raise ValueError(f"Number of frames must have a remainder of 1 when divided by 8, got {num_frames=}")

        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.fps = fps
        self.dataset_length = dataset_length
        self.latent_dim = latent_dim
        self.num_latent_frames = (num_frames - 1) // latent_temporal_compression_ratio + 1
        self.latent_height = height // latent_spatial_compression_ratio
        self.latent_width = width // latent_spatial_compression_ratio
        self.latent_sequence_length = self.num_latent_frames * self.latent_height * self.latent_width
        self.prompt_embed_dim = prompt_embed_dim
        self.prompt_sequence_length = prompt_sequence_length

    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int) -> dict[str, dict[str, Tensor]]:
        return {
            "latent_conditions": {
                "latents": torch.randn(
                    self.latent_dim,
                    self.num_latent_frames,
                    self.latent_height,
                    self.latent_width,
                ),
                "num_frames": self.num_latent_frames,
                "height": self.latent_height,
                "width": self.latent_width,
                "fps": self.fps,
            },
            "text_conditions": {
                "video_prompt_embeds": torch.randn(
                    self.prompt_sequence_length,
                    self.prompt_embed_dim,
                ),
                "audio_prompt_embeds": torch.randn(
                    self.prompt_sequence_length,
                    self.prompt_embed_dim,
                ),
                "prompt_attention_mask": torch.ones(
                    self.prompt_sequence_length,
                    dtype=torch.bool,
                ),
            },
        }


class PrecomputedDataset(Dataset):
    def __init__(self, data_root: str, data_sources: dict[str, str] | list[str] | None = None) -> None:
        """
        Generic dataset for loading precomputed data from multiple sources.
        Args:
            data_root: Root directory containing preprocessed data
            data_sources: Either:
              - Dict mapping directory names to output keys
              - List of directory names (keys will equal values)
              - None (defaults to ["latents", "conditions"])
        Example:
            # Standard mode (list)
            dataset = PrecomputedDataset("data/", ["latents", "conditions"])
            # Standard mode (dict)
            dataset = PrecomputedDataset("data/", {"latents": "latent_conditions", "conditions": "text_conditions"})
            # IC-LoRA mode
            dataset = PrecomputedDataset("data/", ["latents", "conditions", "reference_latents"])
        Note:
            Latents are always returned in non-patchified format [C, F, H, W].
            Legacy patchified format [seq_len, C] is automatically converted.
        """
        super().__init__()

        self.data_root = self._setup_data_root(data_root)
        self.data_sources = self._normalize_data_sources(data_sources)
        self.source_paths = self._setup_source_paths()
        self.sample_files = self._discover_samples()
        self._validate_setup()

    @staticmethod
    def _setup_data_root(data_root: str) -> Path:
        """Setup and validate the data root directory."""
        data_root = Path(data_root).expanduser().resolve()

        if not data_root.exists():
            raise FileNotFoundError(f"Data root directory does not exist: {data_root}")

        # If the given path is the dataset root, use the precomputed subdirectory
        if (data_root / PRECOMPUTED_DIR_NAME).exists():
            data_root = data_root / PRECOMPUTED_DIR_NAME

        return data_root

    @staticmethod
    def _normalize_data_sources(data_sources: dict[str, str] | list[str] | None) -> dict[str, str]:
        """Normalize data_sources input to a consistent dict format."""
        if data_sources is None:
            # Default sources
            return {"latents": "latent_conditions", "conditions": "text_conditions"}
        elif isinstance(data_sources, list):
            # Convert list to dict where keys equal values
            return {source: source for source in data_sources}
        elif isinstance(data_sources, dict):
            return data_sources.copy()
        else:
            raise TypeError(f"data_sources must be dict, list, or None, got {type(data_sources)}")

    def _setup_source_paths(self) -> dict[str, Path]:
        """Map data source names to their actual directory paths."""
        source_paths = {}

        for dir_name in self.data_sources:
            source_path = self.data_root / dir_name
            source_paths[dir_name] = source_path

            # Check that all sources exist.
            if not source_path.exists():
                raise FileNotFoundError(f"Required {dir_name} directory does not exist: {source_path}")

        return source_paths

    def _discover_samples(self) -> dict[str, list[Path]]:
        """Discover all valid sample files across all data sources."""
        # Use first data source as the reference to discover samples
        data_key = "latents" if "latents" in self.data_sources else next(iter(self.data_sources.keys()))
        data_path = self.source_paths[data_key]
        data_files = list(data_path.glob("**/*.pt"))

        if not data_files:
            raise ValueError(f"No data files found in {data_path}")

        # Initialize sample files dict
        sample_files = {output_key: [] for output_key in self.data_sources.values()}

        # For each data file, find corresponding files in other sources
        for data_file in data_files:
            rel_path = data_file.relative_to(data_path)

            # Check if corresponding files exist in ALL sources
            if self._all_source_files_exist(data_file, rel_path):
                self._fill_sample_data_files(data_file, rel_path, sample_files)

        return sample_files

    def _all_source_files_exist(self, data_file: Path, rel_path: Path) -> bool:
        """Check if corresponding files exist in all data sources."""
        for dir_name in self.data_sources:
            expected_path = self._get_expected_file_path(dir_name, data_file, rel_path)
            if not expected_path.exists():
                logger.warning(
                    f"No matching {dir_name} file found for: {data_file.name} (expected in: {expected_path})"
                )
                return False

        return True

    def _get_expected_file_path(self, dir_name: str, data_file: Path, rel_path: Path) -> Path:
        """Get the expected file path for a given data source."""
        source_path = self.source_paths[dir_name]

        # For conditions, handle legacy naming where latent_X.pt maps to condition_X.pt
        if dir_name == "conditions" and data_file.name.startswith("latent_"):
            return source_path / f"condition_{data_file.stem[7:]}.pt"

        return source_path / rel_path

    def _fill_sample_data_files(self, data_file: Path, rel_path: Path, sample_files: dict[str, list[Path]]) -> None:
        """Add a valid sample to the sample_files tracking."""
        for dir_name, output_key in self.data_sources.items():
            expected_path = self._get_expected_file_path(dir_name, data_file, rel_path)
            sample_files[output_key].append(expected_path.relative_to(self.source_paths[dir_name]))

    def _validate_setup(self) -> None:
        """Validate that the dataset setup is correct."""
        if not self.sample_files:
            raise ValueError("No valid samples found - all data sources must have matching files")

        # Verify all output keys have the same number of samples
        sample_counts = {key: len(files) for key, files in self.sample_files.items()}
        if len(set(sample_counts.values())) > 1:
            raise ValueError(f"Mismatched sample counts across sources: {sample_counts}")

    def __len__(self) -> int:
        # Use the first output key as reference count
        first_key = next(iter(self.sample_files.keys()))
        return len(self.sample_files[first_key])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        result = {}

        for dir_name, output_key in self.data_sources.items():
            source_path = self.source_paths[dir_name]
            file_rel_path = self.sample_files[output_key][index]
            file_path = source_path / file_rel_path

            try:
                data = torch.load(file_path, map_location="cpu", weights_only=True)

                # Normalize only video latents. Other sources such as audio_latents
                # and audio_ref_latents have their own schemas.
                if output_key == "latents":
                    data = self._normalize_video_latents(data)

                result[output_key] = data
            except Exception as e:
                raise RuntimeError(f"Failed to load {output_key} from {file_path}: {e}") from e

        # Add index for debugging
        result["idx"] = index
        return result

    @staticmethod
    def _normalize_video_latents(data: dict) -> dict:
        """
        Normalize video latents to non-patchified format [C, F, H, W].
        Used for keeping backward compatibility with legacy datasets.
        """
        latents = data["latents"]

        # Check if latents are in legacy patchified format [seq_len, C]
        if latents.dim() == 2:
            # Legacy format: [seq_len, C] where seq_len = F * H * W
            num_frames = data["num_frames"]
            height = data["height"]
            width = data["width"]

            # Unpatchify: [seq_len, C] -> [C, F, H, W]
            latents = rearrange(
                latents,
                "(f h w) c -> c f h w",
                f=num_frames,
                h=height,
                w=width,
            )

            # Update the data dict with unpatchified latents
            data = data.copy()
            data["latents"] = latents

        return data


class SegmentedDataset(Dataset):
    """
    Dataset for loading segmented embeddings with multi-shot support.

    This dataset works with embeddings created by process_captions2.py,
    which stores embeddings in a segmented format to avoid redundant storage
    of shared global captions.

    Features:
    - Loads .pt files created by process_captions2.py
    - Dynamically concatenates segments for each shot
    - Supports selecting specific shots per sample
    - Compatible with existing training pipeline output format

    Directory structure expected:
        data_root/
            latents/
                video_001.pt
                video_002.pt
                ...
            conditions/
                video_001.pt  # Note: .pt extension
                video_002.pt
                ...

    Usage:
        dataset = SegmentedDataset(
            data_root="path/to/data",
            max_length=1024,
            shot_selection="random",  # "first" | "all" | "multi"
        )

        sample = dataset[0]
        # sample = {
        #     "latent_conditions": {...},
        #     "text_conditions": {
        #         "video_prompt_embeds": [1, 1024, 4096],
        #         "audio_prompt_embeds": [1, 1024, 2048],
        #         "prompt_attention_mask": [1, 1024],
        #     },
        #     "shot_id": 2,           # (single-shot modes)
        #     "shot_cut_frames": [...],
        #     "audio_timestamps": [...],
        #     # multi-shot mode also adds:
        #     "text_global_range":  Tensor[2]          (global token start/end)
        #     "text_shot_ranges":   Tensor[N_shots, 2] (per-shot token start/end, -1 padded)
        # }
    """

    def __init__(
        self,
        data_root: str,
        data_sources: dict[str, str] | list[str] | None = None,
        max_length: int = 1024,
        shot_selection: Literal["random", "first", "all", "multi"] = "random",
        include_speech: bool = False,
        include_sound: bool = False,
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        require_shots: bool = False,
        ref_audio_metadata_path: str | None = None,
        max_ref_audio_speakers: int = 8,
        max_ref_audio_tokens: int = 64,
        visible_roles_metadata_path: str | None = None,
        max_visible_speakers: int = 8,
    ) -> None:
        """
        Args:
            data_root: Root directory containing preprocessed data
            data_sources: Data source mapping (defaults to latents + conditions)
            max_length: Maximum sequence length for prompt embeddings
            shot_selection: How to select shots:
                - "random": Randomly select one shot per sample
                - "first": Always use the first shot
                - "all": Return all shots as separate samples (multiplies dataset size)
            include_speech: Include speech_global in embedding concatenation
            include_sound: Include sound_global in embedding concatenation
            device: Target device for embeddings
            dtype: Target dtype for embeddings
            require_shots: If True, raise an error when a sample has no shot info
                (set to True when sparse-attention modes require real shot IDs).
        """
        super().__init__()

        self.data_root = self._setup_data_root(data_root)
        self.data_sources = self._normalize_data_sources(data_sources)
        self.source_paths = self._setup_source_paths()
        self.max_length = max_length
        self.shot_selection = shot_selection
        self.include_speech = include_speech
        self.include_sound = include_sound
        self.device = device
        self.dtype = dtype
        self.require_shots = require_shots
        self.max_ref_audio_speakers = max_ref_audio_speakers
        self.max_ref_audio_tokens = max_ref_audio_tokens
        self.ref_audio_index = self._load_ref_audio_index(ref_audio_metadata_path)
        self.visible_role_index = (
            load_visible_role_index(
                visible_roles_metadata_path,
                max_speakers=max_visible_speakers,
            )
            if visible_roles_metadata_path
            else {}
        )

        self.loader = SegmentedEmbeddingLoader(
            max_length=max_length,
            device=device,
            dtype=dtype,
        )

        self.sample_files = self._discover_samples()
        self._filter_samples_with_visible_roles()
        if self.shot_selection == "multi":
            # Multi-shot loading reads all shot/text boundaries per sample in __getitem__.
            # Precomputing shot_info here would scan every condition file on every DDP rank.
            self._shot_info = {}
        else:
            self._shot_info = self._build_shot_info()
        self._validate_setup()

    @staticmethod
    def _media_key_variants(media_path: str) -> set[str]:
        if not media_path:
            return set()
        media = Path(media_path)
        pt = media.with_suffix(".pt")
        variants = {
            media.as_posix(),
            pt.as_posix(),
            media.name,
            pt.name,
        }
        parts = pt.parts
        for i in range(len(parts)):
            variants.add(Path(*parts[i:]).as_posix())
        return {v.strip("/") for v in variants if v}

    def _load_ref_audio_index(self, metadata_path: str | None) -> dict[str, dict[int, str]]:
        if not metadata_path:
            return {}

        path = Path(metadata_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Ref audio metadata does not exist: {path}")

        index: dict[str, dict[int, str]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            refs_by_role: dict[int, str] = {}
            for ref in row.get("refs", []):
                role = str(ref.get("role", "")).lower()
                if not role.startswith("character"):
                    continue
                try:
                    role_id = int(role.removeprefix("character"))
                except ValueError:
                    continue
                if role_id < 1 or role_id > self.max_ref_audio_speakers:
                    continue
                latent_path = ref.get("latent_path")
                if latent_path:
                    refs_by_role[role_id] = str(latent_path)

            if not refs_by_role:
                continue

            media_path = str(row.get("media_path", ""))
            for key in self._media_key_variants(media_path):
                index[key] = refs_by_role
            sample_pt = str(row.get("sample_pt", ""))
            for key in self._media_key_variants(sample_pt):
                index[key] = refs_by_role

        logger.info(f"Loaded ref audio metadata for {len(index):,} lookup keys from {path}")
        return index

    @staticmethod
    def _pool_ref_audio_latents(latents: torch.Tensor) -> torch.Tensor:
        """Pool [C,T,F] audio VAE latents into one [C*F] speaker/style embedding."""
        latents = latents.detach()
        if latents.dim() != 3:
            raise ValueError(f"Expected ref audio latents [C,T,F], got {tuple(latents.shape)}")
        return rearrange(latents, "c t f -> t (c f)").mean(dim=0).detach()

    def _tokenize_ref_audio_latents(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert [C,T,F] audio VAE latents into a fixed-length [L,C*F] token memory."""
        latents = latents.detach()
        if latents.dim() != 3:
            raise ValueError(f"Expected ref audio latents [C,T,F], got {tuple(latents.shape)}")
        tokens = rearrange(latents, "c t f -> t (c f)").float().detach()
        if tokens.shape[0] > self.max_ref_audio_tokens:
            indices = torch.linspace(0, tokens.shape[0] - 1, self.max_ref_audio_tokens).round().long()
            tokens = tokens.index_select(0, indices)
        token_mask = torch.ones(tokens.shape[0], dtype=torch.bool)
        if tokens.shape[0] < self.max_ref_audio_tokens:
            pad = torch.zeros(self.max_ref_audio_tokens - tokens.shape[0], tokens.shape[1], dtype=tokens.dtype)
            tokens = torch.cat([tokens, pad], dim=0)
            token_mask = torch.cat([token_mask, torch.zeros(pad.shape[0], dtype=torch.bool)], dim=0)
        return tokens, token_mask

    def _load_ref_audio_for_sample(self, rel_path: Path) -> dict[str, torch.Tensor]:
        ref_embeds = torch.zeros(self.max_ref_audio_speakers + 1, 128, dtype=torch.float32)
        ref_tokens = torch.zeros(
            self.max_ref_audio_speakers + 1,
            self.max_ref_audio_tokens,
            128,
            dtype=torch.float32,
        )
        ref_token_mask = torch.zeros(
            self.max_ref_audio_speakers + 1,
            self.max_ref_audio_tokens,
            dtype=torch.bool,
        )
        ref_available = torch.zeros(self.max_ref_audio_speakers + 1, dtype=torch.bool)
        refs_by_role = self.ref_audio_index.get(rel_path.as_posix().strip("/"))
        if refs_by_role is None:
            refs_by_role = self.ref_audio_index.get(rel_path.name)
        if not refs_by_role:
            return {"embeds": ref_embeds, "tokens": ref_tokens, "token_mask": ref_token_mask, "available": ref_available}

        for role_id, latent_path in refs_by_role.items():
            try:
                data = torch.load(latent_path, map_location="cpu", weights_only=True)
                latents = data["latents"]
                ref_embeds[role_id] = self._pool_ref_audio_latents(latents).float().detach()
                tokens, token_mask = self._tokenize_ref_audio_latents(latents)
                ref_tokens[role_id] = tokens
                ref_token_mask[role_id] = token_mask
                ref_available[role_id] = True
            except Exception as e:
                logger.warning(f"Failed to load ref audio latent {latent_path}: {e}")
        return {"embeds": ref_embeds, "tokens": ref_tokens, "token_mask": ref_token_mask, "available": ref_available}

    @staticmethod
    def _setup_data_root(data_root: str) -> Path:
        """Setup and validate the data root directory."""
        data_root = Path(data_root).expanduser().resolve()
        if not data_root.exists():
            raise FileNotFoundError(f"Data root directory does not exist: {data_root}")
        if (data_root / PRECOMPUTED_DIR_NAME).exists():
            data_root = data_root / PRECOMPUTED_DIR_NAME
        return data_root

    @staticmethod
    def _normalize_data_sources(data_sources: dict[str, str] | list[str] | None) -> dict[str, str]:
        """Normalize data_sources to dict format."""
        if data_sources is None:
            return {"latents": "latent_conditions", "conditions": "text_conditions"}
        elif isinstance(data_sources, list):
            return {source: source for source in data_sources}
        elif isinstance(data_sources, dict):
            return data_sources.copy()
        else:
            raise TypeError(f"data_sources must be dict, list, or None, got {type(data_sources)}")

    def _setup_source_paths(self) -> dict[str, Path]:
        """Map data source names to their directory paths."""
        source_paths = {}
        for dir_name in self.data_sources:
            source_path = self.data_root / dir_name
            if not source_path.exists():
                raise FileNotFoundError(f"Required {dir_name} directory does not exist: {source_path}")
            source_paths[dir_name] = source_path
        return source_paths

    def _discover_samples(self) -> dict[str, list[Path]]:
        """Discover all valid sample files."""
        # Use latents as reference
        data_key = "latents" if "latents" in self.data_sources else next(iter(self.data_sources.keys()))
        data_path = self.source_paths[data_key]

        # Look for latent files
        latent_files = list(data_path.glob("**/*.pt"))

        if not latent_files:
            raise ValueError(f"No latent files found in {data_path}")

        sample_files = {output_key: [] for output_key in self.data_sources.values()}

        for latent_file in latent_files:
            rel_path = latent_file.relative_to(data_path)

            # Check if corresponding condition file exists (with .segmented.pt extension)
            if self._all_source_files_exist_segmented(latent_file, rel_path):
                self._fill_sample_data_files_segmented(latent_file, rel_path, sample_files)

        return sample_files

    def _filter_samples_with_visible_roles(self) -> None:
        if not self.visible_role_index:
            return

        data_key = "latents" if "latents" in self.data_sources else next(iter(self.data_sources.keys()))
        output_key = self.data_sources[data_key]
        reference_files = self.sample_files[output_key]
        keep_indices = [
            idx
            for idx, rel_path in enumerate(reference_files)
            if resolve_visible_roles(self.visible_role_index, rel_path) is not None
        ]
        if not keep_indices:
            raise ValueError("Visible-role metadata has no intersection with the precomputed dataset")

        original_count = len(reference_files)
        self.sample_files = {
            key: [paths[idx] for idx in keep_indices]
            for key, paths in self.sample_files.items()
        }
        logger.info(
            "Visible-role dataset intersection retained %s/%s samples",
            f"{len(keep_indices):,}",
            f"{original_count:,}",
        )

    def _all_source_files_exist_segmented(self, latent_file: Path, rel_path: Path) -> bool:
        """Check if corresponding files exist (with .pt for conditions)."""
        for dir_name in self.data_sources:
            if dir_name == "latents":
                continue  # Already checked

            source_path = self.source_paths[dir_name]
            # For conditions, look for .pt
            if dir_name == "conditions":
                expected_path = source_path / rel_path.with_suffix(".pt")
            else:
                expected_path = source_path / rel_path

            if not expected_path.exists():
                logger.warning(f"No matching {dir_name} file for: {latent_file.name}")
                return False

        return True

    def _fill_sample_data_files_segmented(
        self, latent_file: Path, rel_path: Path, sample_files: dict[str, list[Path]]
    ) -> None:
        """Add valid sample to tracking."""
        for dir_name, output_key in self.data_sources.items():
            source_path = self.source_paths[dir_name]
            if dir_name == "conditions":
                file_path = source_path / rel_path.with_suffix(".pt")
            else:
                file_path = source_path / rel_path
            sample_files[output_key].append(file_path.relative_to(source_path))

    def _build_shot_info(self) -> dict[int, list[int]]:
        """
        Build mapping from sample index to available shot IDs.

        Returns:
            Dict mapping sample_index -> list of shot_ids
        """
        shot_info = {}
        conditions_key = self.data_sources.get("conditions", "text_conditions")

        for idx, rel_path in enumerate(self.sample_files.get(conditions_key, [])):
            conditions_path = self.source_paths["conditions"] / rel_path
            try:
                # First try to get shot IDs from shot_locals
                shot_ids = self.loader.get_shot_ids(conditions_path)
                if shot_ids:
                    shot_info[idx] = shot_ids
                else:
                    # Fallback: infer from shot_cut_frames in metadata
                    metadata = self.loader.get_metadata(conditions_path)
                    shot_cut_frames = metadata.get("shot_cut_frames", [])
                    if shot_cut_frames:
                        # shot_cut_frames contains frame indices where shots start
                        # e.g., [53, 101, 141, 181] means 4 shots with IDs 1, 2, 3, 4
                        shot_info[idx] = list(range(1, len(shot_cut_frames) + 1))
                    else:
                        if self.require_shots:
                            # Re-raise so the outer except block doesn't swallow it.
                            raise ValueError(
                                f"No shot info found in {conditions_path} but shot-aware sparse "
                                f"attention is enabled (require_shots=True). Re-preprocess the "
                                f"dataset with process_captions2.py to generate segmented embeddings."
                            )
                        logger.warning(f"No shots found in {conditions_path}, defaulting to shot 1")
                        shot_info[idx] = [1]  # Default to shot 1 if empty
            except ValueError:
                raise  # Always propagate ValueError (includes require_shots errors)
            except Exception as e:
                logger.warning(f"Failed to get shot info from {conditions_path}: {e}")
                shot_info[idx] = [1]  # Default to shot 1

        return shot_info

    def _validate_setup(self) -> None:
        """Validate dataset setup."""
        if not self.sample_files:
            raise ValueError("No valid samples found")

        sample_counts = {key: len(files) for key, files in self.sample_files.items()}
        if len(set(sample_counts.values())) > 1:
            raise ValueError(f"Mismatched sample counts: {sample_counts}")

    # Maximum number of shots padded in text_shot_ranges tensor (for DataLoader collation)
    _MAX_SHOTS_PADDED: int = 16

    def __len__(self) -> int:
        base_count = len(next(iter(self.sample_files.values())))
        if self.shot_selection == "all":
            # Count total shots across all samples
            return sum(len(shots) for shots in self._shot_info.values())
        return base_count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        """Get a sample.

        Extra keys added by this dataset (all modes):
            "shot_cut_frames":  list[int] – video frame indices of shot boundaries
            "audio_timestamps": list[float] – audio segment start times in seconds

        Extra keys in "multi" mode:
            "text_global_range":  LongTensor[2]                  – (start, end) of global tokens
            "text_shot_ranges":   LongTensor[_MAX_SHOTS_PADDED, 2] – per-shot token ranges,
                                  rows beyond num_shots are filled with -1
        """
        # Map index to actual sample and shot
        if self.shot_selection == "all":
            sample_idx, shot_id = self._map_index_to_sample_and_shot(index)
        else:
            sample_idx = index
            shot_id = self._select_shot(sample_idx) if self.shot_selection != "multi" else -1

        result = {}

        # Load data from each source
        for dir_name, output_key in self.data_sources.items():
            source_path = self.source_paths[dir_name]
            file_rel_path = self.sample_files[output_key][sample_idx]
            file_path = source_path / file_rel_path

            try:
                if output_key == "audio_text_conditions":
                    if self.shot_selection != "multi":
                        raise ValueError("audio_text_conditions currently requires shot_selection='multi'")
                    loaded = self.loader.load_all_shots_with_boundaries(
                        file_path,
                        include_speech=True,
                        include_sound=False,
                    )
                    data = {
                        "video_prompt_embeds": loaded["video_prompt_embeds"].squeeze(0),
                        "audio_prompt_embeds": (
                            loaded["audio_prompt_embeds"].squeeze(0)
                            if loaded["audio_prompt_embeds"] is not None
                            else None
                        ),
                        "prompt_attention_mask": loaded["prompt_attention_mask"].squeeze(0),
                    }
                    tb = loaded["text_boundaries"]
                    result["audio_text_global_range"] = torch.tensor(
                        list(tb["global"]), dtype=torch.long
                    )
                    result["audio_text_vision_global_range"] = torch.tensor(
                        list(tb.get("vision_global", (0, 0))), dtype=torch.long
                    )
                    result["audio_text_speech_global_range"] = torch.tensor(
                        list(tb.get("speech_global", (0, 0))), dtype=torch.long
                    )
                    result["audio_text_sound_global_range"] = torch.tensor(
                        list(tb.get("sound_global", (0, 0))), dtype=torch.long
                    )
                    audio_ranges_padded = torch.full(
                        (self._MAX_SHOTS_PADDED, 2), -1, dtype=torch.long
                    )
                    for i, (s, e) in enumerate(tb.get("audio", [])):
                        if i >= self._MAX_SHOTS_PADDED:
                            break
                        audio_ranges_padded[i, 0] = s
                        audio_ranges_padded[i, 1] = e
                    result["audio_text_audio_ranges"] = audio_ranges_padded
                    result["audio_text_total_valid"] = loaded["text_total_valid"]
                    result[output_key] = data
                elif dir_name == "conditions":
                    metadata = self.loader.get_metadata(file_path)
                    result["shot_cut_frames"] = metadata.get("shot_cut_frames", [])
                    result["audio_timestamps"] = metadata.get("audio_timestamps", [])
                    result["audio_segments"] = metadata.get("audio_segments", [])
                    result["shot_ids"] = metadata.get("shot_ids", [])

                    if self.shot_selection == "multi":
                        # Load ALL shots concatenated with per-segment token boundaries
                        loaded = self.loader.load_all_shots_with_boundaries(
                            file_path,
                            include_speech=self.include_speech,
                            include_sound=self.include_sound,
                        )
                        data = {
                            "video_prompt_embeds": loaded["video_prompt_embeds"].squeeze(0),
                            "audio_prompt_embeds": (
                                loaded["audio_prompt_embeds"].squeeze(0)
                                if loaded["audio_prompt_embeds"] is not None
                                else None
                            ),
                            "prompt_attention_mask": loaded["prompt_attention_mask"].squeeze(0),
                        }
                        # Pack text boundaries as fixed-size tensors for DataLoader collation
                        tb = loaded["text_boundaries"]
                        result["text_global_range"] = torch.tensor(
                            list(tb["global"]), dtype=torch.long
                        )
                        result["text_vision_global_range"] = torch.tensor(
                            list(tb.get("vision_global", (0, 0))), dtype=torch.long
                        )
                        result["text_speech_global_range"] = torch.tensor(
                            list(tb.get("speech_global", (0, 0))), dtype=torch.long
                        )
                        result["text_sound_global_range"] = torch.tensor(
                            list(tb.get("sound_global", (0, 0))), dtype=torch.long
                        )
                        shot_ranges_padded = torch.full(
                            (self._MAX_SHOTS_PADDED, 2), -1, dtype=torch.long
                        )
                        for i, (s, e) in enumerate(tb["shots"]):
                            if i >= self._MAX_SHOTS_PADDED:
                                break
                            shot_ranges_padded[i, 0] = s
                            shot_ranges_padded[i, 1] = e
                        result["text_shot_ranges"] = shot_ranges_padded
                        result["text_total_valid"] = loaded["text_total_valid"]
                        audio_ranges_padded = torch.full(
                            (self._MAX_SHOTS_PADDED, 2), -1, dtype=torch.long
                        )
                        for i, (s, e) in enumerate(tb.get("audio", [])):
                            if i >= self._MAX_SHOTS_PADDED:
                                break
                            audio_ranges_padded[i, 0] = s
                            audio_ranges_padded[i, 1] = e
                        result["text_audio_ranges"] = audio_ranges_padded
                    else:
                        # Single-shot loading (original behaviour)
                        loaded = self.loader.load_for_shot(
                            file_path,
                            shot_id=shot_id,
                            include_speech=self.include_speech,
                            include_sound=self.include_sound,
                        )
                        data = {
                            "video_prompt_embeds": loaded["video_prompt_embeds"].squeeze(0),
                            "audio_prompt_embeds": (
                                loaded["audio_prompt_embeds"].squeeze(0)
                                if loaded["audio_prompt_embeds"] is not None
                                else None
                            ),
                            "prompt_attention_mask": loaded["prompt_attention_mask"].squeeze(0),
                        }

                    result[output_key] = data
                else:
                    data = torch.load(file_path, map_location="cpu", weights_only=True)
                    if output_key == "latents":
                        data = PrecomputedDataset._normalize_video_latents(data)
                    result[output_key] = data

            except Exception as e:
                raise RuntimeError(f"Failed to load {output_key} from {file_path}: {e}") from e

        result["idx"] = sample_idx
        result["shot_id"] = shot_id
        if self.visible_role_index:
            latents_key = self.data_sources.get("latents", next(iter(self.sample_files.keys())))
            sample_rel_path = self.sample_files[latents_key][sample_idx]
            visible_roles = resolve_visible_roles(self.visible_role_index, sample_rel_path)
            if visible_roles is None:
                raise RuntimeError(f"Missing visible-role metadata for {sample_rel_path}")
            result["sample_key"] = sample_rel_path.as_posix()
            result["visible_roles"] = [
                {"shot_id": sid, "visible_roles": sorted(role_ids)}
                for sid, role_ids in sorted(visible_roles.items())
            ]
        if self.ref_audio_index:
            latents_key = self.data_sources.get("latents", next(iter(self.sample_files.keys())))
            result["ref_audio"] = self._load_ref_audio_for_sample(self.sample_files[latents_key][sample_idx])
        return result

    def _select_shot(self, sample_idx: int) -> int:
        """Select a shot for the given sample."""
        available_shots = self._shot_info.get(sample_idx, [1])

        if self.shot_selection == "first":
            return available_shots[0]
        elif self.shot_selection == "random":
            import random
            return random.choice(available_shots)
        else:
            return available_shots[0]

    def _map_index_to_sample_and_shot(self, index: int) -> tuple[int, int]:
        """Map flattened index to (sample_idx, shot_id) for 'all' mode."""
        accumulated = 0
        for sample_idx, shots in sorted(self._shot_info.items()):
            num_shots = len(shots)
            if accumulated + num_shots > index:
                shot_offset = index - accumulated
                return sample_idx, shots[shot_offset]
            accumulated += num_shots

        raise IndexError(f"Index {index} out of range for dataset with {accumulated} total shots")


def segmented_collate_fn(batch: list[dict]) -> dict:
    """
    Custom collate function for SegmentedDataset.

    Problem solved:
      Default DataLoader collate fails when batch elements contain
      Python lists of variable length (shot_cut_frames, audio_timestamps,
      shot_ids) or None values (audio_prompt_embeds).

    Rules:
      - Variable-length Python lists  → kept as list-of-lists (not stacked).
      - Nested dicts                  → collated recursively.
      - Tensors                       → torch.stack(dim=0) as normal.
      - None values                   → kept as None.
      - int / float scalars           → torch.tensor([...]).
    """
    # Keys whose values are plain Python lists with variable length
    LIST_KEYS = {
        "shot_cut_frames",
        "audio_timestamps",
        "audio_segments",
        "shot_ids",
        "visible_roles",
    }

    result: dict = {}

    for key in batch[0].keys():
        values = [sample[key] for sample in batch]

        if key in LIST_KEYS:
            result[key] = values  # list-of-lists

        elif isinstance(values[0], dict):
            result[key] = segmented_collate_fn(values)

        elif all(v is None for v in values):
            result[key] = None

        elif isinstance(values[0], torch.Tensor):
            result[key] = torch.stack(values, dim=0)

        else:
            # int / float scalars
            try:
                result[key] = torch.tensor(values)
            except Exception:
                result[key] = values

    return result
