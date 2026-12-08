"""masklm-fast: MaskLM-0.8B on a CPU with ONNX Runtime, from one compact model folder.

    from masklm_fast import load
    from masklm import Card, Field

    model = load("masklm-0.8b-fast")          # a folder made by `python -m masklm_fast.build`, or a Hugging Face repo id
    result = model.extract(text, [Card("person", "the name of a person")])

`load` returns the reference package's own `masklm.MaskLM`: `extract`, `extract_batch`, cards, decode profiles and post-processing are
unchanged; only the backbone runs on ONNX Runtime."""
from __future__ import annotations

import os

__version__ = "0.1.0.dev0"
__all__ = ["load"]


def load(path_or_repo: str, *, threads: int | None = None, profile: str | None = None, revision: str | None = None,
         providers: list | None = None, subfolder: str = "onnx", device: str = "cpu", backbone: str | None = None):
    """path_or_repo: a compact model folder (config.json, heads.safetensors, backbone.onnx + .data) or a Hugging Face repo id
    holding one in `subfolder` (default "onnx", as in mask-lm/MaskLM-0.8B; only that folder is downloaded; "" for a repo whose root is
    the folder). threads: CPU threads for ONNX Runtime and PyTorch (default: min(8, cpu count)). profile: a decode profile of config.json
    (default "default", the profile behind the reported numbers). device: "cpu", or "cuda" with onnxruntime-gpu installed.
    The tokenizer is not in the folder: it is fetched once from the base model's repository at the revision config.json pins (about
    23 MB, no weights); backbone: a local folder with the base model's config.json and tokenizer files instead."""
    from .light import load_light
    path = path_or_repo
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path_or_repo, revision=revision, allow_patterns=[f"{subfolder}/*"] if subfolder else None)
    if subfolder and not os.path.exists(os.path.join(path, "backbone.onnx")) and os.path.exists(os.path.join(path, subfolder, "backbone.onnx")):
        path = os.path.join(path, subfolder)
    threads = threads or min(8, os.cpu_count() or 1)
    return load_light(path, threads=threads, profile=profile, providers=providers, device=device, backbone=backbone)
