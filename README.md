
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
- **No GPU, no PyTorch.** The whole model is one ONNX graph, run by ONNX Runtime. A page of text takes 2 to 3 seconds on a desktop processor.
- **About twice as fast** as the standard MaskLM package (PyTorch) on the same processor, with the same output on 202 of 203 test documents.
- **Small.** The packages take about 120 MB, and the model is one 1.6 GB download.

## What you need

| | Minimum | Better |
|---|---|---|
| Memory (RAM) | 8 GB, for texts of a few pages | 16 GB, for texts of any length |
| Processor | 64-bit Intel or AMD, 2 cores | 4 or more recent cores |
| Free disk space | 3 GB | |
| System | Windows 11 or Linux, with Python 3.10 or newer (tested with 3.10, 3.12 and 3.13) and git | |
| GPU | not used | |

With 8 GB, close other large programs first: reading one page takes about 3.5 GB, and ten pages about 4.5 GB ([details](#memory)). Tested on Windows 11 and Debian 13;
macOS has not been tested.

Have an NVIDIA GPU, or many thousands of documents? Use the [standard package](https://huggingface.co/mask-lm/MaskLM-0.8B) on the GPU: it is far
faster there.

## How fast is it?

Seconds per text, once the model is loaded. A page is 500 words; a *card* is one thing to find.

| | Desktop PC, 8 threads | 4 cores | 2 cores | 4 low-power cores |
|---|---|---|---|---|
| One page, 1 card | 2-3 | 3 | 5 | 13 |
| One page, 5 cards, `fast` setting | 2-3 | 3 | 5 | 13 |
| One page, 5 cards, default setting | 11 | 15 | 24 | 62 |
| Ten pages, 5 cards, `fast` setting | 24-34 | 33 | 62 | 126 |

Measured on one desktop PC (Intel Core i7-14700). The other columns are the same PC held to 4 or 2 of its fast cores, and to 4 of its slower, low-power cores, as a rough guide to smaller machines. Your own times will differ.

As an example, 200 contracts of two pages each, with five things to find in each, should take about 20 minutes on four recent cores with the
`fast` setting, and up to an hour and a half on low-power ones.

## Install

```bash
pip install "masklm-fast @ git+https://github.com/whitew1994WW/masklm-fast"
```

That is all: Windows or Linux, with Python 3.10 or newer and git. It installs ONNX Runtime, NumPy, `tokenizers` and `huggingface_hub`; the model
itself is downloaded the first time you load it. On Windows, `huggingface_hub` may then warn about symbolic links; you can ignore that.

## Quick start

```python
from masklm_fast import Card, Field, load

model = load(profile="fast")    # the first run downloads the model, 1.6 GB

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

Loading takes 4 to 8 seconds, so load once and keep the model in memory. `model.extract_batch(texts, cards)` reads several texts with the same cards.

### Without this package

The [`onnx/` folder of the model repository](https://huggingface.co/mask-lm/MaskLM-0.8B/tree/main/onnx) is complete on its own: the model, its tokenizer and a
copy of this code. With `pip install onnxruntime numpy tokenizers` and that folder on your disk, `load(".")` runs from inside it, offline. Its README
shows how, and describes the model's inputs and outputs for use from other languages.

### `fast` or `default`?

| | `load(..., profile="fast")` | `load(...)` |
|---|---|---|
| How it reads | up to 12 cards at once | once per card (related cards share a reading) |
| Time for five cards on a page | 2-3 s | 11 s |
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

The standard `masklm` package runs the model with PyTorch and is built for a GPU. masklm-fast is a separate, small runtime for processors:

- **The whole model is one ONNX graph**, `model.onnx`: token ids and cards in, scored objects out, each with a mask over the text and the start and end
  of its fields' values. Nothing else computes with the model's weights.
- **One text at a time**, at its own length, so no time goes into padding. The attention is ONNX Runtime's tiled (flash) kernel, so memory grows with the
  length of the text, not with its square.
- **The weights** are stored as float16 and computed in float32, with the LoRA adapters merged in.
- **The code around it** is about 1,900 lines of Python and NumPy: the cards written as tokens, the decode, and the fixed post-processing rules. It gives
  the same results as the standard package's, and its cards (`Card`, `Field`) and results have the same form; cards made with `masklm.Card` work too.

`load()` takes a Hugging Face repo id (default `mask-lm/MaskLM-0.8B`) or a folder with the model's files. `threads=` sets the CPU threads (default: 8, or the
number of logical processors if lower) and `revision=` pins a commit of the model repository. `device="cuda"` asks for ONNX Runtime's CUDA provider
(with `onnxruntime-gpu`); this version has been tested on the CPU only, and on a GPU the standard package is the faster choice.

## Compared with the standard package

Intel Core i7-14700, 64 GB RAM, Windows 11, 8 threads. Seconds for the same 60 documents with their cards (17,471 words, at most 600 in one), after a
warm-up:

| | Standard `masklm` (PyTorch, float32) | **masklm-fast** | |
|---|---|---|---|
| `default` | 593 s | **283 s** | 2.1 times as fast |
| `fast` | 293 s | **134 s** | 2.2 times as fast |
| Load | 27-28 s | 4-15 s | |
| Model download | 1.97 GB + 1.7 GB base model | 1.63 GB | |

On a GPU (RTX 4070 Ti SUPER) the standard package reads about 20 short documents a second, which no processor comes near.

**Same output.** On 203 development documents with their cards, the `default` setting gives the same objects, spans and fields as the standard package on
202; on the other one, one field of one record has a different span. With `fast`, 145 of the 146 documents of up to 600 words are the same. Version 0.2 gives
the same answers as version 0.1 on all 203 documents, with both settings, and takes about the same time; it loads faster and needs less memory.

**Coming from version 0.1?** It kept PyTorch and needed the `masklm` package as well. Your code should keep working: `load()` takes the same arguments, except
`backbone=`, which is gone, and cards made with `masklm.Card` are still accepted. You no longer need PyTorch or the clone of the model repository.

## Memory

Peak memory of the whole Python process (Windows 11, 8 threads):

| Text | Peak memory |
|---|---|
| model loaded | 3.3 GB |
| one page (500 words) | 3.5 GB |
| ten pages (5,000 words) | 4.4 GB |
| thirty pages (15,000 words) | 6.5 GB |

The number of cards makes little difference. In a Linux container, one page runs within a limit of 4 GB (not 3), ten pages within 8 GB and thirty pages within 12 GB. The longest piece the model reads at once is 16,384 tokens, about 24 pages; longer texts are
read in overlapping pieces, so memory stops growing there.

Integer quantisation was tried and left out: dynamic int8 moved the last hidden state by 15 % (relative L2), and 8-bit weight-only quantisation by 1.8 %
while running slower than float32. Float16 storage moves it by 0.04 %.

## Build the model folder

The `onnx/` folder of the model repository was built this way; you need this only to rebuild it. A rebuild gives the same weight files byte for byte;
the graph file can differ between PyTorch versions.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/mask-lm/MaskLM-0.8B    # the standard package, code only
pip install ./MaskLM-0.8B
pip install "masklm-fast[build] @ git+https://github.com/whitew1994WW/masklm-fast"
python -m masklm_fast.build --release mask-lm/MaskLM-0.8B --out masklm-0.8b-onnx
```

This loads the standard model once on the CPU (it downloads the release weights and the base model the first time), merges the LoRA adapters, exports the
backbone and the heads, joins them into one graph, and checks the backbone and the finished model against the original:

```
masklm-0.8b-onnx/
  model.onnx            the graph
  backbone.onnx.data    the backbone with its embedding table, float16 weights (1.51 GB)
  heads.onnx.data       the weights of everything after it (115 MB)
  tokenizer.json        the base model's tokenizer with the model's marker tokens
  config.json           the release config + a "masklm_fast" section (file hashes)
```

It takes about seven minutes on the PC above and needs more than 18 GB of RAM. `--weights fp32` keeps float32 weights (3 GB).

## How it works

The backbone of MaskLM-0.8B is Qwen3.5-0.8B's text model made bidirectional: the full-attention layers attend over the whole text, and each Gated
DeltaNet layer runs its recurrence forwards and on the reversed text and adds the two. `masklm_fast/backbone.py` writes this as one plain PyTorch module
with the LoRA adapters merged in; the recurrence is the chunked gated delta rule (chunks of 64 tokens; the within-chunk triangular solve by recursive
block inversion; the across-chunk recurrence as a `scan`, which exports to an ONNX `Loop`), so one ONNX graph takes any length. The attention exports as
ONNX Runtime's `com.microsoft.MultiHeadAttention`, which never holds the length × length score matrix; it has no key mask, so the graph takes one
sequence per call.

`masklm_fast/heads.py` does the same for what follows the backbone: the span and sentence proposals, the three-layer decoder that turns each proposal into an
object, and the field pointers. `masklm_fast/graph.py` joins both into `model.onnx`; `masklm_fast/graph_io.py` lists its inputs and outputs. These files and
`build.py` need PyTorch and are used only to build the model. At run time, `sequence.py` writes the request as tokens, `model.py` calls the graph, and
`decode.py`, `records.py` and `rules.py` turn its outputs into results.

## Tests

```bash
git clone https://github.com/whitew1994WW/masklm-fast
cd masklm-fast
pip install -e ".[test]"
pytest tests                                                     # without the model: no download
hf download mask-lm/MaskLM-0.8B --include "onnx/*" --local-dir MaskLM-0.8B
MASKLM_FAST_PACKAGE=MaskLM-0.8B pytest tests                     # with the model
```

With the `[build]` extra installed, the backbone's export is tested too; with the `masklm` package installed and `MASKLM_RELEASE=mask-lm/MaskLM-0.8B` set, the
answers are compared with the standard package's.

## Licence

Apache 2.0, like the model. Copyright 2026 William White. `masklm_fast/backbone.py` follows the layer code of Hugging Face transformers' Qwen3.5
implementation (Apache 2.0).
