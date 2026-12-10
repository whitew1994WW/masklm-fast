<p align="center">
  <img src="assets/logo.svg" alt="MaskLM logo" width="120">
</p>

<h1 align="center">masklm-fast</h1>

<p align="center"><b>Fast local inference for <a href="https://huggingface.co/mask-lm/MaskLM-0.8B">MaskLM-0.8B</a> on a CPU.</b><br>
Extraction from text with task cards, on your own machine, from one compact model folder.</p>

<p align="center">
  <a href="https://mask-lm.com">Website and demo</a> ·
  <a href="https://huggingface.co/mask-lm/MaskLM-0.8B">Model</a> ·
  <a href="LICENSE">Apache 2.0</a>
</p>

---

> **Status: early release.** Tested end to end from a clean install on Windows 11 and Linux (Debian 13), with Python 3.12, PyTorch 2.15 and
> ONNX Runtime 1.32. macOS has not been tested.

## What it does

MaskLM-0.8B reads a text and a list of cards (what to find, in plain words) and returns character spans of the text. The reference
`masklm` package, shipped with the model, runs it with PyTorch. On a CPU almost all of its time goes into the backbone, in padded batches.
masklm-fast replaces only the backbone:

- **The backbone runs on ONNX Runtime**, one sequence at a time, so no time goes into padding. Its attention is ONNX Runtime's tiled
  (flash) attention kernel, so memory grows with the length of the text, not with its square.
- **One compact model folder** (1.63 GB): the LoRA adapters merged into the backbone weights, stored as float16 and computed in float32,
  plus the heads. No download of the base model's weights: only its tokenizer is fetched (about 23 MB, once, at the revision the model
  pins).
- **Everything else is the reference code**: the cards, the decode, the decode profiles and the post-processing are the `masklm`
  package's own, so `load()` returns the same `MaskLM` object with the same `extract` API.
- **Checked against the reference.** The merged backbone matches the reference backbone to a relative difference of 1e-6 (float32) and
  4e-4 (float16 storage) at the last hidden state. On 203 development documents with their cards, 202 give the same objects, spans
  and fields as the reference package on the CPU (1,199 objects); on the 203rd, one field of one record has a different span (token
  F1 against the reference 0.9998).

masklm-fast is for CPUs. On a machine with a CUDA GPU, use the reference package's GPU path (bf16, flash-attention and fused
DeltaNet kernels). `load(..., device="cuda")` runs the compact folder on ONNX Runtime's CUDA provider (with `onnxruntime-gpu`
installed), but the reference GPU path is 3.6× faster (see the GPU rows in the speed table).

## Install

masklm-fast needs the reference `masklm` package (heads, decode, post-processing), which ships in the model repository:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/mask-lm/MaskLM-0.8B   # the code; the weights are not needed here
pip install -e ./MaskLM-0.8B
pip install "masklm-fast @ git+https://github.com/whitew1994WW/masklm-fast"
```

(On Windows PowerShell, set `$env:GIT_LFS_SKIP_SMUDGE = "1"` before the clone.) Python 3.10 or newer. On Linux, PyTorch from PyPI brings
several gigabytes of CUDA libraries; for a CPU-only install, run `pip install torch --index-url https://download.pytorch.org/whl/cpu`
first.

## Quick start

```python
from masklm import Card, Field
from masklm_fast import load

model = load("mask-lm/MaskLM-0.8B")       # downloads its onnx/ folder (1.63 GB) and the tokenizer (23 MB) once; threads=8 by default
print(model.info()["path"]["backbone_runner"])   # "onnxruntime"

text = "Invoice 4711 from Northwind Ltd, dated 3 March 2025, total EUR 1,250.00. Contact: Ada Lovelace."

result = model.extract(text, [
    Card("person", "the name of a person", grouping="mentions"),                                 # mention card
    Card("invoice total", "the grand total of the invoice, with currency", grouping="single"),   # value card
    Card("invoice", "an invoice", grouping="instances", fields=[                                 # record card
        Field("number", "the invoice number"),
        Field("supplier", "the company that issued the invoice"),
        Field("date", "the invoice date"),
    ]),
])

for o in result:
    print(o.type, round(o.confidence, 2), [(s.start, s.end, s.text) for s in o.spans])
    for name, f in o.fields.items():
        print("   ", name, f.text, f.span)
```

`load()` also takes the path of a local compact folder (for one you built yourself, see [below](#build-the-compact-model)), and
`revision=` pins a commit of the model repository. The first `load()` after installing is slower (about a minute more), because PyTorch
compiles a few small pieces of the heads and caches them; the first `extract()` call also warms up. `model.extract_batch(texts, cards)`
reads several texts with the same cards. Everything the model card says about `extract` (thresholds, overlap, long texts, decode
profiles, post-processing) holds unchanged: `load(path, profile="fast")` selects a decode profile.

## Cards

A card names what to find and says it in words; the model reads both. In short:

| Card key | Meaning |
|---|---|
| `name`, `description` | What to find. Both are read by the model; wording matters. |
| `grouping` | `mentions`: one object per occurrence. `instances`: one object per distinct thing (with `fields`: one record per thing). `single`: the one best value. |
| `granularity` | `sentence`: objects are whole sentences. Default: word-snapped spans. |
| `conditions` | A list of rules in plain words, e.g. `["only amounts in euro", "not the total"]`. |
| `fields` | `Field(name, description)`: named values of a record card. |
| `max_count`, `may_overlap`, `max_records` | Keep at most k objects; let a card's objects share tokens with others; one record per text. |

The full card format, the output format and the limitations are on the [model card](https://huggingface.co/mask-lm/MaskLM-0.8B).

## Speed

Intel Core i7-14700 (20 cores), 64 GB RAM, Windows 11; NVIDIA RTX 4070 Ti SUPER for the GPU rows. Same model, same documents
(60 short documents with their cards, 49.5k characters); before each timed pass, one warm-up decode of the first 10 documents.

| Path | Device | Threads | Load | Decode | Model download |
|---|---|---|---|---|---|
| reference `masklm` (PyTorch, float32) | CPU | 8 | 8-12 s ¹ | 537 s / 878 s (0.11 / 0.07 docs/s) | 1.97 GB + 1.7 GB base model |
| **masklm-fast** (ONNX Runtime, float16 weights, float32 compute) | CPU | 8 | 8-29 s ¹ | **199 s / 284 s (0.30 / 0.21 docs/s): 2.7× / 3.1× faster** | 1.63 GB + 23 MB tokenizer |
| reference `masklm` (bf16, flash-attention, fla) | GPU | – | 15 s | 21.4 docs/s ² | 1.97 GB + 1.7 GB base model |
| masklm-fast, ONNX Runtime's CUDA provider (TF32) | GPU | – | 8 s | 5.9 docs/s ² | 1.63 GB + 23 MB tokenizer |

The two CPU rows were timed as two pairs, each back to back on an otherwise idle machine: the first pair masklm-fast first, the second
the reference first. The machine ran both paths slower during the second pair, so the speed-up is given per pair. Both paths give the
same output on 59 of the 60 documents in both pairs. On the 60th, the reference keeps one object at the confidence threshold (0.40)
and masklm-fast drops it, so token F1 against the reference is 0.9999.

¹ Load times vary with the disk cache and between runs. ² Measured on 1,118 documents of the same kind, of which the 60 above are the
first 60: 52.3 s and 189.7 s. The two GPU paths give the same output on 1,007 of the 1,118 documents. Against the CPU reference on the
first 60, masklm-fast on the GPU gives the same output on 57 and the reference GPU path (bf16) on 47.

Where the time goes: on the CPU, the backbone takes over 97 % of the decode on both paths. The reference runs it in padded batches
(180k tokens for these 60 documents), masklm-fast one document at a time (73k tokens, the text itself) and 1.1-1.3× faster per token
(377 against 338 tokens/s in the first pair, 264 against 207 in the second).
Backbone alone, one sequence per call (8 threads, 27 sequences of 84-445 tokens): PyTorch float32 219 tokens/s, ONNX Runtime float32
344 tokens/s, ONNX Runtime with float16 weights 335 tokens/s.

Memory, backbone alone, one sequence, 8 threads: 3.6 GB once loaded, about 4 GB for a text of a few hundred tokens, 6.7 GB at 4,096
tokens and 13 GB at 16,000 tokens, the longest piece the model reads at once (longer texts are split). Before the attention ran tiled,
16,000 tokens took 28.5 GB.

Integer quantisation was tried and left out: dynamic int8 (int8 activations) moved the last hidden state by 15 % (relative L2) and 8-bit
weight-only quantisation by 1.8 % while running slower than float32. Float16 storage moves it by 0.04 %.

## Build the compact model

The `onnx/` folder of the model repository was built this way; you need this only to rebuild it. A rebuild gives the same weight files
byte for byte; the graph file `backbone.onnx` can differ between PyTorch versions.

```bash
pip install "masklm-fast[build] @ git+https://github.com/whitew1994WW/masklm-fast"
python -m masklm_fast.build --release mask-lm/MaskLM-0.8B --out masklm-0.8b-fast
```

This loads the reference model once on the CPU (it downloads the release weights and the base model the first time), merges the LoRA
adapters, checks the merged backbone against the reference, exports it to ONNX, runs the ONNX file in ONNX Runtime against the
reference again and writes the folder:

```
masklm-0.8b-fast/
  config.json            the release config + a "masklm_fast" section (file hashes)
  heads.safetensors      every weight outside the backbone (119 MB)
  backbone.onnx(.data)   the backbone with its embedding table, float16 weights (1.51 GB)
```

The base model's config and tokenizer files are not in the folder: `load()` fetches them once from `Qwen/Qwen3.5-0.8B` at the revision
`config.json` pins (into the Hugging Face cache; offline, from the cache), as the reference package does. `load(path, backbone=folder)`
uses a local copy instead.

About five minutes on the CPU above. The reference model alone takes about 18 GB of RAM in float32, so plan for more than that.
`--weights fp32` keeps float32 weights (3 GB, bit-for-bit the merged float32 backbone).

## How it works

The backbone of MaskLM-0.8B is Qwen3.5-0.8B's text model made bidirectional: the full-attention layers attend over the whole text, and
each Gated DeltaNet layer runs its recurrence forwards and on the reversed text and adds the two. `masklm_fast/backbone.py` writes this as
one plain PyTorch module with the LoRA adapters merged in; the recurrence is the chunked gated delta rule (chunks of 64 tokens; the
within-chunk triangular solve by recursive block inversion; the across-chunk recurrence as a `scan`, which exports to an ONNX `Loop`), so
one ONNX graph takes any length. The attention exports as ONNX Runtime's `com.microsoft.MultiHeadAttention`, which runs tiled on the CPU
and never holds the length × length score matrix; it has no key mask, so the graph takes one sequence per call, which is how
masklm-fast runs it. `masklm_fast/light.py` runs the reference package's loader with a stand-in for its backbone class that calls the
ONNX graph; the heads come from `heads.safetensors`.

## Tests

With the `masklm` package installed as above:

```bash
git clone https://github.com/whitew1994WW/masklm-fast
cd masklm-fast
pip install -e ".[test]"
pytest tests                                                     # unit tests on a tiny random backbone (no download)
hf download mask-lm/MaskLM-0.8B --include "onnx/*" --local-dir compact
MASKLM_FAST_PACKAGE=compact pytest tests                         # + the compact folder: hashes, extraction, batches
MASKLM_FAST_PACKAGE=compact MASKLM_RELEASE=mask-lm/MaskLM-0.8B pytest tests   # + the same output as the reference on a CPU
```

## Licence

Apache 2.0, like the model. Copyright 2026 William White. `masklm_fast/backbone.py` follows the layer code of Hugging Face transformers'
Qwen3.5 implementation (Apache 2.0).
