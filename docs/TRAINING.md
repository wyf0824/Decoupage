# Training and preprocessing

`packages/ltx-trainer/scripts/train.py` loads a YAML configuration and trains
through Accelerate. The two configurations in `configs/` were derived from
the actual step6000 and step3100 output configurations with storage paths
normalized. `!!python/tuple` was converted to an ordinary YAML sequence so
that the existing `yaml.safe_load` training entry point can read the files.
The rank, target modules, losses, schedules, seed and optimization settings
were retained. The inference-source snapshot's trainer is bundled; it is not
asserted to be the byte-for-byte source used by the historical training jobs.

Before training, replace the checkpoint/data/sidecar/output paths. The 15s
configuration requires the earlier Joint-AV step6900 initialization adapter;
the 60s configuration requires stage1 step2600. These parent adapters and
all training datasets are not included.

```bash
accelerate launch packages/ltx-trainer/scripts/train.py configs/train_15s.yaml
accelerate launch packages/ltx-trainer/scripts/train.py configs/train_60s.yaml
```

Configure Accelerate and GPU count for your own environment. The original
settings used 16 GPUs for 15s and 48 GPUs for 60s; changing batch/world size
changes effective training. No training was run while preparing this branch.

Preprocessing entry points `process_dataset.py`, `process_captions.py`,
`process_videos.py` and `decode_latents.py` are retained beside `train.py`.
Use their help in a configured environment and ensure audio latents plus
shot/role metadata match the training strategy. The scripts are research
utilities, not a redistributable copy of the original data collection pipeline.
