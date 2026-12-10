
<p align="center">
  <img src="assets/logo.svg" alt="MaskLM logo" width="120">
</p>

<h1 align="center">masklm-fast</h1>

<p align="center"><b>Run <a href="https://huggingface.co/mask-lm/MaskLM-0.8B">MaskLM-0.8B</a> on an ordinary PC, without a GPU.</b><br>
Describe what to find in plain words; get back the exact pieces of your text, with their positions.</p>

<p align="center">
  <a href="https://mask-lm.com/masklm-fast">Article</a> ·
  <a href="https://mask-lm.com/playground">Try it in the browser</a> ·
  <a href="https://huggingface.co/mask-lm/MaskLM-0.8B">Model</a> ·
  <a href="LICENSE">Apache 2.0</a>
</p>

---

- **Private.** The text is read on your own machine. After the first download it works offline, with no API key and no cost per document.
- **No GPU.** A page of text takes about 3 seconds on a desktop processor.
- **2.5 to 3 times faster** than the standard MaskLM package (PyTorch) on the same processor, with the same output on 202 of 203 test documents.
- **One 1.6 GB model download**, less than half of what the standard package needs.

## What you need

| | Minimum | Better |
|---|---|---|
| Memory (RAM) | 8 GB, for texts of a page or two | 16 GB, for texts up to about ten pages |
| Processor | 64-bit Intel or AMD, 2 cores | 4 or more recent cores |
| Free disk space | 4 GB | |
| System | Windows 11 or Linux, with Python 3.10 or newer (tested with 3.12) and git | |
| GPU | not used | |

With 8 GB, close other large programs first: reading one page takes about 4.5 GB in all ([details](#memory)). Tested on Windows 11 and Debian 13;
macOS has not been tested.

Have an NVIDIA GPU, or many thousands of documents? Use the [standard package](https://huggingface.co/mask-lm/MaskLM-0.8B) on the GPU: it is far
faster there.

## How fast is it?

Seconds per text, once the model is loaded. A page is 500 words; a *card* is one thing to find.

| | Desktop PC, 8 threads | 4 cores | 2 cores | 4 low-power cores |
|---|---|---|---|---|
| One page, 1 card | 3 | 4 | 6 | 13 |
| One page, 5 cards, `fast` setting | 3 | 4 | 6 | 14 |
| One page, 5 cards, default setting | 14-18 | 19 | 28 | 64 |
| Ten pages, 5 cards, `fast` setting | 23-29 | 34 | 57 | 124 |

Measured on one desktop PC (Intel Core i7-14700). The other columns are the same PC held to 4 or 2 of its fast cores, and to 4 of its slower, low-power cores, as a rough guide to smaller machines. Your own times will differ.

As an example, 200 contracts of two pages each, with five things to find in each, should take about 20 to 30 minutes on four recent cores with the
`fast` setting, and up to an hour and a half on low-power ones.

## Install

Windows (PowerShell):

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"     # skip the full-size model: only the code is needed
git clone https://huggingface.co/mask-lm/MaskLM-0.8B
pip install ./MaskLM-0.8B
pip install "masklm-fast @ git+https://github.com/whitew1994WW/masklm-fast"
```

Linux:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu    # Linux only: without this, pip fetches gigabytes of GPU libraries
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/mask-lm/MaskLM-0.8B
pip install ./MaskLM-0.8B
pip install "masklm-fast @ git+https://github.com/whitew1994WW/masklm-fast"
```

The clone brings the `masklm` package, which holds the cards and everything around the model; you can delete the folder afterwards.

## Quick start

```python
from masklm import Card, Field
from masklm_fast import load

model = load("mask-lm/MaskLM-0.8B", profile="fast")    # the first run downloads 1.6 GB

text = "Invoice 4711 from Northwind Ltd, dated 3 March 2025, total EUR 1,250.00. Contact: Ada Lovelace."

result = model.extract(text, [
    Card("person", "the name of a person"),
    Card("invoice total", "the grand total of the invoice, with currency", grouping="single"),
    Card("invoice", "an invoice", grouping="instances", fields=[
        Field("number", "the invoice number"),
        Field("supplier", "the company that issued the invoice"),
        Field("date", "the invoice date"),
    ]),
])

for o in result:
    print(o.type, round(o.confidence, 2), [(s.start, s.end, s.text) for s in o.spans])
    for name, f in o.fields.items():
        print("   ", name, "=", f.text)
```

```
invoice 1.0 [(8, 12, '4711'), (18, 31, 'Northwind Ltd'), (39, 51, '3 March 2025')]
    number = 4711
    supplier = Northwind Ltd
    date = 3 March 2025
invoice total 1.0 [(59, 71, 'EUR 1,250.00')]
person 1.0 [(82, 94, 'Ada Lovelace')]
```

Every result is a slice of your text: `text[start:end]` is the value. The number after the name is the model's confidence, from 0 to 1.

The first `load()` after installing can take up to a minute longer, because PyTorch compiles a few small parts and caches them. Later loads take
10 to 30 seconds, so load once and keep the model in memory. A few log lines while loading are normal. `model.extract_batch(texts, cards)` reads several texts with the same cards.

### `fast` or `default`?

| | `load(..., profile="fast")` | `load(...)` |
|---|---|---|
| How it reads | up to 12 cards at once | once per card (related cards share a reading) |
| Time for five cards on a page | about 3 s | 14-18 s |
| Cards answered exactly on [mask-bench](https://huggingface.co/datasets/mask-lm/mask-bench), our benchmark ¹ | 66.5 % | 70.9 % |

With one card the two are the same. With several, start with `fast`, and use the default when accuracy matters more than time.

¹ Exactly: nothing missing and nothing extra. So about a third of the answers have at least one mistake; check the results where mistakes matter.
Measured with the standard package on a GPU. With `fast`, masklm-fast gives the same output as the standard package on 145 of 146 development documents.

## Cards

A card names what to find and says it in words; the model reads both, so the wording matters.

| Card key | Meaning |
|---|---|
| `name`, `description` | What to find. |
| `grouping` | `mentions` (the default): one object per occurrence. `instances`: one object per distinct thing (with `fields`: one record per thing). `single`: the one best value. |
| `conditions` | A list of rules in plain words, e.g. `["only amounts in euro", "not the total"]`. |
| `fields` | `Field(name, description)`: the named values of a record. |
| `granularity` | `sentence`: objects are whole sentences. Default: spans of whole words. |
| `max_count`, `may_overlap`, `max_records` | Keep at most k objects; let a card's objects share words with others; one record per text. |

The full card format, the output format and the benchmark results are on the [model card](https://huggingface.co/mask-lm/MaskLM-0.8B).

## Limits

- **English only.**
- **It can miss things.** A miss is silent, so do not use it as your only control for redaction or compliance.
- **Larger models are more accurate.** The [release article](https://mask-lm.com/release) compares them.
- **Long texts are slow and need memory.** Split them into pages or sections if you can.

---

# Details

## What it does

The standard `masklm` package runs the model with PyTorch. On a CPU almost all of its time goes into the backbone, in padded batches. masklm-fast
replaces only the backbone:

- **The backbone runs on ONNX Runtime**, one sequence at a time, so no time goes into padding. Its attention is ONNX Runtime's tiled (flash) kernel,
  so memory grows with the length of the text, not with its square.
- **One compact model folder** (1.63 GB): the LoRA adapters merged into the backbone weights, stored as float16 and computed in float32, plus the
  heads. The base model's weights are not needed, only its tokenizer (23 MB, at the revision the model pins).
- **Everything else is the standard package's own code**: cards, decode, decode profiles and post-processing. `load()` returns the same `MaskLM`
  object with the same `extract` API.

`load()` also takes the path of a local compact folder. `threads=` sets the CPU threads (default: 8, or the number of logical processors if lower) and
`revision=` pins a commit of the model repository. `load(..., device="cuda")` runs the folder on ONNX Runtime's CUDA provider (with
`onnxruntime-gpu`), but the standard package's GPU path is 3.6× faster.

## Compared with the standard package

Intel Core i7-14700, 64 GB RAM, Windows 11; NVIDIA RTX 4070 Ti SUPER for the GPU rows. The CPU
rows with `default` and the GPU rows read short documents with their cards (49.5k characters in the 60 of the CPU rows); the rows with `fast` read
another 60 documents of up to 600 words (17.5k words). Before each timed pass, one warm-up decode of the first 10 documents.

| Path | Device | Load | Decode | Model download |
|---|---|---|---|---|
| standard `masklm` (PyTorch, float32), `default` | CPU, 8 threads | 8-12 s ¹ | 537 s / 878 s | 1.97 GB + 1.7 GB base model |
| **masklm-fast**, `default` | CPU, 8 threads | 8-29 s ¹ | **199 s / 284 s: 2.7× / 3.1× as fast** | 1.63 GB + 23 MB tokenizer |
| standard `masklm`, `fast` | CPU, 8 threads | | 346 s / 344 s | |
| **masklm-fast**, `fast` | CPU, 8 threads | | **138 s / 138 s: 2.5× / 2.5× as fast** | |
| standard `masklm` (bf16, flash-attention, fla) | GPU | 15 s | 21.4 documents/s ² | 1.97 GB + 1.7 GB base model |
| masklm-fast, ONNX Runtime's CUDA provider | GPU | 8 s | 5.9 documents/s ² | 1.63 GB + 23 MB tokenizer |

Each CPU comparison is two pairs, run back to back on an otherwise idle machine: masklm-fast first in one, the standard package first in the other. With
`default`, the machine ran both slower during the second pair, so the speed-up is given per pair.

**Same output.** On 203 development documents with their cards (default profile, CPU), 202 give the same objects, spans and fields as the standard
package (1,199 objects); on the other one, one field of one record has a different span. With `fast`, 145 of the 146 documents of up to 600 words give the same. The merged backbone matches the original to a relative
difference of 1e-6 (float32) and 4e-4 (float16 storage) at the last hidden state.

**Where the time goes.** The backbone takes over 97 % of the decode on both paths. With `default`, the standard package reads 180k tokens for the 60
documents, padding included; masklm-fast reads 73k, and is 1.1-1.3× faster per token.

¹ Load times vary with the disk cache. ² On 1,118 documents of the same kind. The two GPU paths give the same output on 1,007 of them.

## Memory

Peak memory of the whole Python process (Windows 11, 8 threads):

| Text | Peak memory |
|---|---|
| model loaded | 3.9 GB |
| one page (500 words) | 4.5 GB |
| ten pages (5,000 words) | 8.0 GB |
| thirty pages (15,000 words) | 13.3 GB |

The number of cards makes little difference. It also runs in a Linux container limited to 5 GB (one page) or 16 GB (thirty pages), and runs out of memory at 4 GB. The longest piece the model reads at once is 16,384 tokens, about 24 pages; longer texts are
read in overlapping pieces, so memory stops growing there.

Integer quantisation was tried and left out: dynamic int8 moved the last hidden state by 15 % (relative L2), and 8-bit weight-only quantisation by 1.8 %
while running slower than float32. Float16 storage moves it by 0.04 %.

## Build the compact model

The `onnx/` folder of the model repository was built this way; you need this only to rebuild it. A rebuild gives the same weight files byte for byte;
the graph file `backbone.onnx` can differ between PyTorch versions.

```bash
pip install "masklm-fast[build] @ git+https://github.com/whitew1994WW/masklm-fast"
python -m masklm_fast.build --release mask-lm/MaskLM-0.8B --out masklm-0.8b-fast
```

This loads the standard model once on the CPU (it downloads the release weights and the base model the first time), merges the LoRA adapters, checks
the merged backbone against the original, exports it to ONNX, checks the ONNX file the same way and writes the folder:

```
masklm-0.8b-fast/
  config.json            the release config + a "masklm_fast" section (file hashes)
  heads.safetensors      every weight outside the backbone (119 MB)
  backbone.onnx(.data)   the backbone with its embedding table, float16 weights (1.51 GB)
```

It takes about five minutes on the PC above and needs more than 18 GB of RAM. `--weights fp32` keeps float32 weights (3 GB, bit-for-bit the merged
float32 backbone). `load(path, backbone=folder)` reads the tokenizer from a local folder instead of the Hugging Face cache.

## How it works

The backbone of MaskLM-0.8B is Qwen3.5-0.8B's text model made bidirectional: the full-attention layers attend over the whole text, and each Gated
DeltaNet layer runs its recurrence forwards and on the reversed text and adds the two. `masklm_fast/backbone.py` writes this as one plain PyTorch module
with the LoRA adapters merged in; the recurrence is the chunked gated delta rule (chunks of 64 tokens; the within-chunk triangular solve by recursive
block inversion; the across-chunk recurrence as a `scan`, which exports to an ONNX `Loop`), so one ONNX graph takes any length. The attention exports as
ONNX Runtime's `com.microsoft.MultiHeadAttention`, which never holds the length × length score matrix; it has no key mask, so the graph takes one
sequence per call. `masklm_fast/light.py` runs the standard package's loader with a stand-in for its backbone class that calls the ONNX graph; the heads
come from `heads.safetensors`.

## Tests

With the `masklm` package installed as above:

```bash
git clone https://github.com/whitew1994WW/masklm-fast
cd masklm-fast
pip install -e ".[test]"
pytest tests                                                     # unit tests on a tiny random backbone (no download)
hf download mask-lm/MaskLM-0.8B --include "onnx/*" --local-dir compact
MASKLM_FAST_PACKAGE=compact pytest tests                         # + the compact folder: hashes, extraction, batches
MASKLM_FAST_PACKAGE=compact MASKLM_RELEASE=mask-lm/MaskLM-0.8B pytest tests   # + the same output as the standard package on a CPU
```

## Licence

Apache 2.0, like the model. Copyright 2026 William White. `masklm_fast/backbone.py` follows the layer code of Hugging Face transformers' Qwen3.5
implementation (Apache 2.0).
