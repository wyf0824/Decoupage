# Checkpoint layout

The repository contains no weights. Expected local paths are:

- `checkpoints/ltx-2.3-22b-dev.safetensors`
- `checkpoints/gemma/` (the text encoder weights, tokenizer and configuration)
- `checkpoints/decoupage-15s-step6000.safetensors`
- `checkpoints/decoupage-60s-step3100.safetensors`

Obtain the [base model](https://huggingface.co/Lightricks/LTX-2.3) and its
recommended Gemma text encoder under their own terms. Download the
[Découpage LoRA weights](https://huggingface.co/ywangpa/Decoupage/tree/main)
into `checkpoints/` and keep their original filenames.

| LoRA | Size (bytes) | SHA-256 |
|---|---:|---|
| 15s All-28 step6000 | 616948544 | `5392aaf2a0de97f3358e4ce9a61b7c1d6c369ed22b83f26d2916b56f464adc6f` |
| 60s two-stage Joint-AV step3100 | 618535584 | `0173ab057810e4e43d48ae3ed33571fe760c28f31548c7872b886c28f1ed992e` |

The published files match the original research checkpoints. You can also
download [SHA256SUMS](https://huggingface.co/ywangpa/Decoupage/resolve/main/SHA256SUMS)
and run `shasum -a 256 -c SHA256SUMS` from the directory containing both adapters.
