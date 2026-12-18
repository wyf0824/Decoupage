# Découpage

**Directorial Audio-Visual Control for Long Multi-Shot Video Generation**

[Paper](https://arxiv.org/abs/2611.18866) · [Project page](https://wyf0824.github.io/decoupage/) · [Hugging Face weights](https://huggingface.co/ywangpa/Decoupage) · [Video comparisons](https://wyf0824.github.io/decoupage/supplementary/#comparison) · [Training](docs/TRAINING.md) · [Citation](#citation)

Yifan Wang, Hao Ouyang, Qiuyu Wang, Yihao Meng, Wen Wang, Zeyue Tian, Yichong Lu, Hanlin Wang, Qingyan Bai, Zichen Liu, Yujun Shen, and Qifeng Chen

A director can cut to a listener while the speaker finishes a sentence off-screen.
Découpage lets you write that cut and that line on separate timelines, then
generates video and sound together. It builds on [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)
and uses character tags to track who is in the frame and who is speaking.

> **Model weights** · Download the [15-second LoRA](https://huggingface.co/ywangpa/Decoupage/resolve/main/decoupage-15s-step6000.safetensors)
> or the [60-second LoRA](https://huggingface.co/ywangpa/Decoupage/resolve/main/decoupage-60s-step3100.safetensors)
> from Hugging Face for the example you want to run. You can validate both
> screenplays with Python alone.

## A cut and a line of dialogue

In the [15-second example](examples/demo_15s.csv), the first engineer tests a lamp.
The camera cuts at **5 s**, but the second engineer only starts speaking at **6 s**.

| Time | On screen | Soundtrack |
| --- | --- | --- |
| 0–4 s | Engineer 1 faces the camera | Engineer 1 says “The lamp is ready for our test.” |
| 4–5 s | The first shot continues | Room tone |
| 5–6 s | Cut to Engineer 1 listening | Room tone continues |
| 6–10 s | Stay on the listener | Engineer 2 says “I can see the light from over here.” off-screen |
| 10–15 s | Cut to Engineer 2 beside the lamp | Room tone |

**Dual-schedule temporal cross-attention** lets visual descriptions follow shot
boundaries while speech follows its own start and end times. **Directorial Lip-sync**
uses the visible speaker state to decide when speech should drive mouth motion.
During off-screen dialogue, the `nullkv` route supplies audio keys and values from
a parallel no-speech condition to the video stream. The original audio stream
still produces the soundtrack.

## Try the examples on CPU

Run commands from the repository root. These checks validate CSV structure,
sample IDs, required prompt fields, and cut positions. They do not load the model.

```bash
python3 scripts/validate_inputs.py examples/demo_15s.csv 15 nullkv
python3 scripts/validate_inputs.py examples/demo_60s.csv 60 native
```

Each example should print `Validated 1 input rows`. To run the full CPU test
suite, install `pytest` and `PyYAML`, then run `python3 -m pytest tests -q`.
The launcher tests substitute a mock for GPU inference.

## Generate a video

### 1. Install the packages

Use Linux, an NVIDIA GPU with a compatible CUDA runtime, and Python 3.11.
The package manifests specify dependency ranges. GPU memory requirements
and a clean CUDA installation have not been verified for this snapshot.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./packages/ltx-core -e ./packages/ltx-pipelines -e ./packages/ltx-trainer
```

### 2. Prepare the checkpoints

Get the [LTX-2.3 22B dev checkpoint](https://huggingface.co/Lightricks/LTX-2.3/tree/main)
and the [Gemma 3 text encoder](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized).
Keep the Gemma configuration, tokenizer, and weights together. Download the
[Découpage adapters from Hugging Face](https://huggingface.co/ywangpa/Decoupage)
with the CLI. Run only the command for the duration you need.

```bash
hf download ywangpa/Decoupage decoupage-15s-step6000.safetensors --local-dir checkpoints
hf download ywangpa/Decoupage decoupage-60s-step3100.safetensors --local-dir checkpoints
```

See [checkpoint sizes and SHA-256 hashes](docs/CHECKPOINTS.md) to verify your download.

```text
checkpoints/
├── ltx-2.3-22b-dev.safetensors
├── gemma/
├── decoupage-15s-step6000.safetensors
└── decoupage-60s-step3100.safetensors
```

For files stored elsewhere, set `BASE_CHECKPOINT`, `GEMMA_ROOT`, or `LORA_PATH`.
An explicit `LORA_PATH` overrides both duration defaults. Unset it or change it
when switching durations.

### 3. Choose a duration

| Example | Frames at 16 fps | LoRA | Default route | Output |
| --- | ---: | --- | --- | --- |
| [15 s](examples/demo_15s.csv) | 241 | Step 6000 | `nullkv` | `outputs/demo_15s/videos/workshop_15s.mp4` |
| [60 s](examples/demo_60s.csv) | 961 | Step 3100 | `native` | `outputs/demo_60s/videos/workshop_60s.mp4` |

```bash
CUDA_VISIBLE_DEVICES=0 bash run_15s.sh examples/demo_15s.csv outputs/demo_15s
CUDA_VISIBLE_DEVICES=0 bash run_60s.sh examples/demo_60s.csv outputs/demo_60s
```

Use a **new output directory** for each run. Both launchers default to 832 × 480,
30 denoising steps, seed 42, CFG 4, and STG 1. Set `STEPS`, `SEED`, or `PYTHON_BIN`
to override the step count, seed, or Python executable. The 60-second launcher
saves the latents and audio, exits the diffusion process, then decodes video in
64-frame tiles with a 24-frame overlap.

### 4. Compare lip-sync behavior

For the same 15-second screenplay, compare the default run above with native
audio-video attention. Watch the listener between 6 and 10 seconds. Both runs
use the same LoRA. The `native` route keeps the standard audio-to-video connection.

```bash
ROUTE=native CUDA_VISIBLE_DEVICES=0 bash run_15s.sh examples/demo_15s.csv outputs/native_15s
```

To enable the visibility-aware route on the longer example, use
`ROUTE=nullkv` with the 60-second launcher.

## Write your own screenplay

Copy an example CSV and keep its header. Each row generates one video.
Use a CSV writer or spreadsheet editor to preserve multiline fields and quoted commas.

| Field | What to write |
| --- | --- |
| `id` | Unique filename stem of up to 128 characters. Start with a letter or digit and use ASCII letters, digits, underscores, or hyphens. |
| `text_prompt` | A scene description under `[VISUAL]`, numbered shots, timed `[SPEECH]` lines, and `[SOUND]` for ambience. |
| `visible_speech_state_prompt` | Required for `nullkv`. Start with a copy of the structured prompt. Tag only visible characters in each shot description. |
| `timestamp` | Optional audio boundaries in seconds. Leave blank when the timed prompt supplies the boundaries. |
| `shot_cut_frames` | Increasing frame indices at 16 fps. The value `"80,160"` places cuts at 5 and 10 seconds. |

The shot parser treats character tags as evidence of visibility. In the example
below, only the listener appears in shot 2. The speaker's tag belongs on the
dialogue line. Use `<NO SPEECH>` for pauses while ambience continues.

```text
[shot 2] [character1] listens alone to a voice off-screen.
```

```text
[4.0-6.0] <NO SPEECH>
[6.0-10.0][character2] I can see the light from over here.
[10.0-15.0] <NO SPEECH>
```

See the [caption parser](packages/ltx-trainer/src/ltx_trainer/shot_caption_parser.py)
and [visibility logic](packages/ltx-trainer/src/ltx_trainer/visible_speaker_conditioning.py)
for the exact rules.

## Training and reproducibility

The [training guide](docs/TRAINING.md) covers preprocessing, initialization, and
Accelerate commands for the [15-second](configs/train_15s.yaml) and
[60-second](configs/train_60s.yaml) configurations. Training requires your own
data and the corresponding initialization adapters. The included trainer comes
from the inference snapshot. Exact reproduction of the original training runs
has not been verified.

See the [source manifest](docs/SOURCE_MANIFEST.json) and [snapshot provenance](docs/RELEASE_PROVENANCE.json)
for details on the included modules and modifications.

## Citation

```bibtex
@misc{wang2026decoupage,
  title         = {{D{\'e}coupage}: Directorial Audio-Visual Control for Long Multi-Shot Video Generation},
  author        = {Yifan Wang and Hao Ouyang and Qiuyu Wang and Yihao Meng and
                   Wen Wang and Zeyue Tian and Yichong Lu and Hanlin Wang and
                   Qingyan Bai and Zichen Liu and Yujun Shen and Qifeng Chen},
  year          = {2026},
  eprint        = {2611.18866},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.18866}
}
```

## License and acknowledgments

Découpage builds on [Lightricks' LTX-2](https://github.com/Lightricks/LTX-2).
See the bundled [LTX-2 Community License Agreement](LICENSE), [attribution notice](NOTICE),
and [legal disclaimer](LEGAL.md) for this snapshot. Gemma and the other third-party
dependencies retain their own terms.
