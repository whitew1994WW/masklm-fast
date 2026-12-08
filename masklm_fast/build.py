"""Build the compact masklm-fast model folder from a MaskLM release (config.json + model.safetensors, as on the Hugging Face model repo).

    python -m masklm_fast.build --release mask-lm/MaskLM-0.8B --out masklm-0.8b-fast [--weights fp16|fp32]

--release: a Hugging Face repo id or a local folder. Needs the `masklm` package of the model repository, `pip install masklm-fast[build]`
(onnx, onnxscript) and, once, the Qwen backbone the release pins (downloaded on first use). About 5 minutes and 20 GB of RAM on a CPU.
Steps:
1. load the reference model on the CPU (float32, its exact path);
2. merge every LoRA adapter into the backbone weights (W + scaling * B @ A, float32) and fold the added-token deltas into the embedding
   table, so the backbone is one plain module (masklm_fast.backbone.IdsBackbone);
3. check it against the reference backbone on a probe batch;
4. export it to ONNX (any length, one sequence per call; the delta-rule recurrence is an ONNX Loop, the attention ONNX Runtime's
   com.microsoft.MultiHeadAttention, which runs tiled on the CPU, without the T x T score matrix); with --weights fp16 (default) every large
   weight is stored as float16 with a Cast in front, which ONNX Runtime folds into float32 constants when the session starts: half the file,
   float32 arithmetic; then run the file in ONNX Runtime on the probe and check it against the reference backbone again. (Int8 was tried and left out: dynamic int8 moved the last hidden state by 15 % relative L2, 8-bit weight-only by 1.8 %
   and ran slower; float16 storage moves it by 0.04 %.)
5. write heads.safetensors (every tensor outside the backbone), config.json (the release config plus a "masklm_fast" section) and, in
   backbone/, the backbone's config.json and tokenizer files (no weights)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def merged_state(bb):
    import torch
    base = bb.model.get_base_model() if hasattr(bb.model, "get_base_model") else bb.model
    sd = {}
    for name, m in base.named_modules():
        if hasattr(m, "base_layer") and hasattr(m, "lora_A") and isinstance(getattr(m, "lora_A"), torch.nn.ModuleDict):
            w = m.base_layer.weight.detach().float()
            for an in (m.active_adapters if hasattr(m, "active_adapters") else list(m.lora_A.keys())):
                if an in m.lora_A:
                    w = w + float(m.scaling[an]) * (m.lora_B[an].weight.detach().float() @ m.lora_A[an].weight.detach().float())
            sd[f"{name}.weight"] = w
    for pname, p in base.named_parameters():
        if "lora_" in pname or ".base_layer." in pname or pname.startswith("embed_tokens."):
            continue
        sd[pname] = p.detach().float()
    return sd, base.config.to_dict()


def input_table(bb):
    """The rows the reference's Backbone._inp gives each token id (without card controls): embedding row, plus extra_embed for added tokens."""
    import torch
    with torch.no_grad():
        ids = torch.arange(bb.model.get_input_embeddings().weight.shape[0])
        x = bb._inp(ids[None])
        x = x["inputs_embeds"] if "inputs_embeds" in x else bb.model.get_input_embeddings()(x["input_ids"])
    return x[0].float().contiguous()


def fp16_weights(src: str, dst: str, min_elems: int = 4096) -> int:
    """Copy of the ONNX model `src` whose float32 initializers of >= min_elems elements are stored as float16, each behind a Cast to
    float32 (folded by ONNX Runtime at session start). -> the number of tensors converted."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(src)
    g = m.graph
    keep, casts = [], []
    for init in g.initializer:
        if init.data_type == onnx.TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elems:
            a = numpy_helper.to_array(init)
            if np.abs(a).max() >= 6e4:
                raise ValueError(f"{init.name} does not fit float16")
            h = numpy_helper.from_array(a.astype(np.float16), init.name + "__fp16")
            keep.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=onnx.TensorProto.FLOAT, name=init.name + "__cast"))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.save(m, dst, save_as_external_data=True, location=os.path.basename(dst) + ".data")
    return len(casts)


def strip_debug_info(path: str) -> int:
    """Remove what the exporter writes for debugging into the graph: every node's metadata (stack traces with the builder's file paths,
    module names) and doc strings, in the main graph, the Loop bodies and the functions. The weights (external data) are not touched;
    the computation is unchanged. Returns the number of metadata entries removed."""
    import onnx
    m = onnx.load(path, load_external_data=False)
    n_removed = 0

    def clean_graph(g):
        nonlocal n_removed
        g.doc_string = ""
        if hasattr(g, "metadata_props"):
            n_removed += len(g.metadata_props)
            del g.metadata_props[:]
        for vi in list(g.input) + list(g.output) + list(g.value_info):
            vi.doc_string = ""
            if hasattr(vi, "metadata_props"):
                n_removed += len(vi.metadata_props)
                del vi.metadata_props[:]
        clean_nodes(g.node)

    def clean_nodes(nodes):
        nonlocal n_removed
        for nd in nodes:
            n_removed += len(nd.metadata_props)
            del nd.metadata_props[:]
            nd.doc_string = ""
            for at in nd.attribute:
                if at.HasField("g"):
                    clean_graph(at.g)
                for sg in at.graphs:
                    clean_graph(sg)

    clean_graph(m.graph)
    for f in m.functions:
        f.doc_string = ""
        if hasattr(f, "metadata_props"):
            n_removed += len(f.metadata_props)
            del f.metadata_props[:]
        clean_nodes(f.node)
    m.doc_string = ""
    onnx.save(m, path)
    return n_removed


def hide_cuda_probes(torch):
    """With CUDA_VISIBLE_DEVICES="" on a machine with a GPU, torch.export's Triton probes index an empty device list; the build runs on the
    CPU, so tell torch there is no CUDA device."""
    import torch.utils._triton as TT
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
    for n in ("has_triton", "has_triton_experimental_host_tma", "has_triton_tensor_descriptor_host_tma", "has_triton_package"):
        if hasattr(TT, n):
            setattr(TT, n, lambda *a, **k: False)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m masklm_fast.build")
    ap.add_argument("--release", required=True, help="a Hugging Face repo id (mask-lm/MaskLM-0.8B) or a local release folder")
    ap.add_argument("--revision", default=None, help="the release revision, with a repo id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="fp16", choices=["fp16", "fp32"],
                    help="how the ONNX file stores the weights; the arithmetic is float32 either way")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--keep_fp32", action="store_true", help="also keep the float32 ONNX file")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.release):
        from huggingface_hub import snapshot_download
        a.release = snapshot_download(a.release, revision=a.revision, allow_patterns=["config.json", "model.safetensors"])
    import torch
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(a.threads)
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        hide_cuda_probes(torch)
    from masklm import MaskLM, engine
    from masklm_fast.backbone import BackboneConfig, IdsBackbone, load_merged_state, onnx_translations
    rep = {"release": a.release}
    t = time.time()
    m = MaskLM.from_pretrained(a.release, device="cpu", cpu_threads=a.threads)
    rep["reference_load_s"] = round(time.time() - t, 1)
    bb = m._s["model"].backbone
    n_orig = int(bb.n_orig_vocab)
    sd, hf = merged_state(bb)
    cfg = BackboneConfig.from_hf(hf)
    table = input_table(bb)
    ib = IdsBackbone(cfg, table.shape[0]).eval()
    load_merged_state(ib.backbone, sd)
    with torch.no_grad():
        ib.table.copy_(table)
    for p in ib.parameters():
        p.requires_grad_(False)

    # 3. probe check against the reference backbone (float32, CPU)
    enc = m._s["enc"]
    ids = torch.tensor([enc.tok("MaskLM probe: Invoice 4711 from Northwind Ltd, dated 3 March 2025, total EUR 1,250.00.",
                                add_special_tokens=False)["input_ids"]])
    am = torch.ones_like(ids)
    with torch.no_grad():
        ref = bb(ids, am).float()
        got = ib(ids, torch.zeros(1, ids.shape[1], cfg.hidden), am.sum(1))
    rep["probe_rel_l2"] = float((got - ref).norm() / ref.norm())
    if rep["probe_rel_l2"] > 1e-4:
        raise SystemExit(f"the merged backbone does not match the reference (relative L2 {rep['probe_rel_l2']:.2e})")
    del m, bb

    # 4. ONNX export
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_fp32")
    os.makedirs(tmp, exist_ok=True)
    ib.backbone.use_scan(True).use_fused_attention(True)   # fused attention has no key mask: rows without padding only
    x_ids = torch.randint(0, 1000, (2, 200))   # batch 2: torch.export fixes any dimension whose example size is 1
    bdim, tdim = torch.export.Dim("batch", max=256), torch.export.Dim("seq", max=65536)
    t = time.time()
    prog = torch.onnx.export(ib, (x_ids, torch.zeros(2, 200, cfg.hidden), torch.tensor([200, 200])), dynamo=True,
                             dynamic_shapes=({0: bdim, 1: tdim}, {0: bdim, 1: tdim}, {0: bdim}),
                             input_names=["input_ids", "extra", "lengths"], output_names=["hidden"], opset_version=21,
                             custom_translation_table=onnx_translations())
    fp32 = os.path.join(tmp, "backbone.onnx")
    prog.save(fp32, external_data=True)
    rep["export_s"] = round(time.time() - t, 1)
    import onnx
    meta = {"hidden": str(cfg.hidden), "n_orig_vocab": str(n_orig),
            "producer": "masklm-fast masklm_fast/build.py"}
    final = os.path.join(a.out, "backbone.onnx")
    t = time.time()
    rep["fp16_tensors"] = fp16_weights(fp32, final) if a.weights == "fp16" else 0
    if a.weights == "fp32":
        onnx.save(onnx.load(fp32), final, save_as_external_data=True, location="backbone.onnx.data")
    rep["convert_s"] = round(time.time() - t, 1)
    rep["debug_info_removed"] = strip_debug_info(final)
    mo = onnx.load(final, load_external_data=False)
    for k, v in meta.items():
        e = mo.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(mo, final)
    if a.keep_fp32:
        shutil.move(tmp, os.path.join(a.out, "fp32"))
    else:
        shutil.rmtree(tmp)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(final, so, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_ids": ids.numpy(), "extra": torch.zeros(1, ids.shape[1], cfg.hidden).numpy(),
                          "lengths": am.sum(1).numpy()})[0]
    del sess
    rep["onnx_probe_rel_l2"] = float((torch.from_numpy(got) - ref).norm() / ref.norm())
    if rep["onnx_probe_rel_l2"] > (2e-3 if a.weights == "fp16" else 1e-4):
        raise SystemExit(f"the ONNX backbone does not match the reference (relative L2 {rep['onnx_probe_rel_l2']:.2e})")

    # 5. heads, config, tokenizer
    rcfg = json.load(open(os.path.join(a.release, "config.json"), encoding="utf-8"))
    full = load_file(os.path.join(a.release, rcfg.get("weights", "model.safetensors")))
    heads = {k: v.contiguous() for k, v in full.items() if not k.startswith("backbone.")}
    save_file(heads, os.path.join(a.out, "heads.safetensors"), metadata={"format": "pt"})
    bdir = engine.pinned_backbone(rcfg)
    os.makedirs(os.path.join(a.out, "backbone"), exist_ok=True)
    for f in TOKENIZER_FILES + ("config.json",):   # the backbone's config and tokenizer (no weights): what the loader reads from --backbone
        if os.path.exists(os.path.join(bdir, f)):
            shutil.copy2(os.path.join(bdir, f), os.path.join(a.out, "backbone", f))
    files = sorted(os.path.relpath(os.path.join(d, f), a.out).replace(os.sep, "/") for d, _, fs in os.walk(a.out) for f in fs)
    rcfg["weights"] = "heads.safetensors"
    rcfg["masklm_fast"] = {"backbone_onnx": "backbone.onnx", "weights": a.weights, "attention": "com.microsoft.MultiHeadAttention",
                           "hidden": cfg.hidden,
                           "files": {f: sha256(os.path.join(a.out, f)) for f in files if f not in ("config.json", "build_report.json")}}
    rcfg.pop("weights_sha256", None)
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rcfg, f, indent=1)
    rep["bytes"] = {f: os.path.getsize(os.path.join(a.out, f)) for f in files}
    json.dump(rep, open(os.path.join(a.out, "build_report.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
