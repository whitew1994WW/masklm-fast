"""masklm-fast: MaskLM-0.8B as one ONNX model, run with ONNX Runtime. No PyTorch.

    from masklm_fast import Card, Field, load

    model = load()                        # downloads the model once (1.6 GB), or load("a/folder") with its files
    result = model.extract(text, [Card("person", "the name of a person")])"""
from __future__ import annotations

import os

from .cards import Card, CardError, Extraction, Field, FieldResult, Result, Span

__version__ = "0.2.0"
__all__ = ["load", "Card", "Field", "CardError", "Result", "Extraction", "FieldResult", "Span"]


def load(path_or_repo: str = "mask-lm/MaskLM-0.8B", *, profile: str | None = None, threads: int | None = None, revision: str | None = None,
         subfolder: str = "onnx", device: str = "cpu", providers: list | None = None):
    """path_or_repo: a Hugging Face repo id, or a folder that holds the model's files (itself or in `subfolder`). From a repo only the five files
    the model needs are downloaded, once. profile: "default" reads the text once per card, "fast" up to 12 cards at once. threads: CPU threads
    (default: 8, or the number of logical processors if lower). revision: a commit of the repo. device: "cpu", or "cuda" with onnxruntime-gpu
    installed; providers: ONNX Runtime providers in place of it."""
    from .model import FILES, MaskLM
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    folder = path_or_repo
    if not os.path.isdir(folder):
        from huggingface_hub import snapshot_download
        folder = snapshot_download(path_or_repo, revision=revision, allow_patterns=[f"{subfolder}/{f}" if subfolder else f for f in FILES])
    if subfolder and not os.path.exists(os.path.join(folder, "model.onnx")) and os.path.isdir(os.path.join(folder, subfolder)):
        folder = os.path.join(folder, subfolder)
    if device == "cuda" and providers is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    model = MaskLM(folder, threads=threads, profile=profile, providers=providers)
    if device == "cuda" and model.session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime did not start its CUDA provider; install onnxruntime-gpu for your CUDA version")
    return model
