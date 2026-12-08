"""Load MaskLM with the backbone on ONNX Runtime and nothing of the Qwen backbone in PyTorch.

The reference package builds the model with its own loader (masklm/engine.py). Here the same loader runs with a stand-in for its Backbone
class: the stand-in holds no weights and its forward calls the ONNX graph, which does the embedding lookup and all backbone layers. The
heads, the decode and the post-processing are the reference package's own code, loaded from a small heads file. So there is no Qwen
weight download, no 248k-row embedding table in PyTorch and no LoRA wrapping at load time."""
from __future__ import annotations

import json
import os
import time

# What the loader reads from the backbone's folder: its config and tokenizer, no weights (about 23 MB for Qwen3.5-0.8B).
BACKBONE_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")


def backbone_dir(package_dir: str, backbone: str | None = None) -> str:
    """The folder with the backbone's config and tokenizer files: `backbone` if given, else the package's own backbone/ folder if it has
    one, else the files of the backbone config.json pins ("backbone" at "backbone_revision"), fetched once into the Hugging Face cache
    (offline: read from the cache), as the reference package does. Only those files: no weights."""
    if backbone:
        return backbone
    local = os.path.join(package_dir, "backbone")
    if os.path.isdir(local):
        return local
    cfg = json.load(open(os.path.join(package_dir, "config.json"), encoding="utf-8"))
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(cfg["backbone"], revision=cfg["backbone_revision"], allow_patterns=list(BACKBONE_FILES))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"the tokenizer of {cfg['backbone']} at revision {cfg['backbone_revision']} is not in the Hugging Face cache and "
                           f"could not be downloaded ({type(e).__name__}); download it once, or pass backbone=<a folder with its config.json "
                           "and tokenizer files>") from e


class OrtIdsBackbone:
    """ONNX graph inputs: input_ids (B, T) int64, extra (B, T, D) float32 (the card-control vectors the reference adds to the input
    embeddings; zeros where none), lengths (B,) int64. Output: hidden (B, T, D) float32. The graph's attention has no key mask (ONNX
    Runtime's tiled MultiHeadAttention), so it is called with one sequence at a time, at its own length."""

    def __init__(self, onnx_path: str, threads: int | None = None, providers: list | None = None, arena: bool = True):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        so.enable_cpu_mem_arena = bool(arena)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t = time.time()
        self.session = ort.InferenceSession(onnx_path, so, providers=providers or ["CPUExecutionProvider"])
        self.load_s = round(time.time() - t, 2)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.hidden = int(meta.get("hidden", 1024))
        self.n_orig_vocab = int(meta.get("n_orig_vocab", 0))
        self.stats = {"calls": 0, "tokens": 0, "seconds": 0.0}

    def _run(self, ids, ex, lens):
        t = time.perf_counter()
        out = self.session.run(None, {"input_ids": ids, "extra": ex, "lengths": lens})[0]
        self.stats["calls"] += 1
        self.stats["tokens"] += int(ids.shape[0] * ids.shape[1])
        self.stats["seconds"] += time.perf_counter() - t
        return out

    def run(self, input_ids, extra, lengths):
        """input_ids (B, T), extra (B, T, D) or None, lengths (B,) -> torch float32 (B, T, D). Each sequence runs at its own length (no
        time spent on padding); positions past a row's length are zeros."""
        import numpy as np
        import torch
        B, T = input_ids.shape
        ids = input_ids.detach().long().cpu().numpy()
        ex = extra.detach().float().cpu().numpy() if extra is not None else None
        out = np.zeros((B, T, self.hidden), np.float32)
        for r, n in enumerate(int(x) for x in lengths):
            if n:
                e = np.ascontiguousarray(ex[r:r + 1, :n]) if ex is not None else np.zeros((1, n, self.hidden), np.float32)
                out[r, :n] = self._run(np.ascontiguousarray(ids[r:r + 1, :n]), e, np.array([n], dtype=np.int64))[0]
        return torch.from_numpy(out)


def stub_backbone_class(ob: OrtIdsBackbone):
    import torch

    class StubBackbone(torch.nn.Module):
        """Stands in for textobj.model.Backbone: no parameters; forward runs the ONNX backbone."""

        def __init__(self, cfg, tokenizer):
            super().__init__()
            self.model = torch.nn.Module()     # the loader hands this to its compile step: nothing in it to compile
            self.hidden = ob.hidden
            self.is_qwen35 = False
            self.ort = ob

        def forward(self, input_ids, attention_mask, extra=None):
            return ob.run(input_ids, extra, attention_mask.sum(1)).to(input_ids.device)

        def forward_varlen(self, input_ids, aux, host, extra=None):
            import torch as _t
            B, T = input_ids.shape
            flat = aux["flat_idx"]
            ids = input_ids.reshape(-1)[flat]
            ex = extra.reshape(B * T, -1)[flat] if extra is not None else None
            lens = [int(n) for n in host["lengths"]]
            Lm = max(lens)
            pid = ids.new_zeros(len(lens), Lm)
            pex = None if ex is None else ex.new_zeros(len(lens), Lm, ex.shape[-1])
            i = 0
            for r, n in enumerate(lens):
                pid[r, :n] = ids[i:i + n]
                if pex is not None:
                    pex[r, :n] = ex[i:i + n]
                i += n
            h = ob.run(pid, pex, _t.tensor(lens))
            h = _t.cat([h[r, :n] for r, n in enumerate(lens)], 0).to(input_ids.device)
            full = h.new_zeros(B * T, h.shape[-1]).index_copy(0, flat, h)
            return full.reshape(B, T, -1)
    return StubBackbone


def load_light(package_dir: str, *, threads: int = 8, profile: str | None = None, providers: list | None = None, onnx_name: str = "backbone.onnx",
               device: str = "cpu", backbone: str | None = None):
    """package_dir holds: config.json (the release config), heads.safetensors (every tensor of model.safetensors outside the backbone)
    and the ONNX backbone. The backbone's config and tokenizer files come from `backbone_dir` (see there). Returns a masklm.MaskLM.
    device "cuda": the backbone on ONNX Runtime's CUDA provider (needs onnxruntime-gpu) and the heads on the GPU."""
    import torch   # before onnxruntime: on Windows torch puts its CUDA libraries on the DLL path, which onnxruntime-gpu can use
    from masklm import engine
    from masklm.pipeline import MaskLM
    engine.ensure_vendor_on_path()
    import textobj.model as TM
    torch.set_num_threads(threads)
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if device == "cuda" and providers is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    bdir = backbone_dir(package_dir, backbone)
    ob = OrtIdsBackbone(os.path.join(package_dir, onnx_name), threads=threads, providers=providers)
    if device == "cuda" and ob.session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"ONNX Runtime did not start its CUDA provider (providers {ob.session.get_providers()}); "
                           "install onnxruntime-gpu for your CUDA version")
    real = TM.Backbone
    TM.Backbone = stub_backbone_class(ob)
    try:
        state = engine.load_model(package_dir, weights=os.path.join(package_dir, "heads.safetensors"), device=device, profile=profile,
                                  backbone=bdir, cpu_threads=threads, runner="torch")
    finally:
        TM.Backbone = real
    state["path"].update(backbone_runner="onnxruntime", onnx=onnx_name, ort_session_s=ob.load_s,
                         ort_providers=ob.session.get_providers())
    return MaskLM(state, package_dir)
