<p align="center">
  <img src="assets/logo.svg" alt="MaskLM logo" width="120">
</p>

<h1 align="center">masklm-fast</h1>

<p align="center"><b>Fast local inference for <a href="https://huggingface.co/mask-lm/MaskLM-0.8B">MaskLM-0.8B</a>.</b><br>
Extraction from text with task cards, on your own machine.</p>

<p align="center">
  <a href="https://mask-lm.com">Website and demo</a> ·
  <a href="https://huggingface.co/mask-lm/MaskLM-0.8B">Model</a> ·
  <a href="LICENSE">Apache 2.0</a>
</p>

---

> **Status: work in progress.** Nothing here is ready to use yet. Until it is, use the `masklm` package shipped with the model
> (see the [model card](https://huggingface.co/mask-lm/MaskLM-0.8B)).

## What this repository is for

MaskLM-0.8B reads a text and a list of cards (what to find, in plain words) and returns character spans of the text. The reference
package runs it with PyTorch. This repository aims to make local inference as fast and as light to install as possible:

- **A compact model file.** One download that holds everything the decode needs: the LoRA adapters merged into the backbone, plus the heads.
  No separate download of the Qwen backbone.
- **An ONNX backbone for CPUs**, quantised where that leaves the outputs unchanged in practice, run with ONNX Runtime.
- **The fastest available path on a GPU**, chosen automatically.
- **The same outputs as the reference package.** Every runtime is checked against the reference decode before it is offered, and
  any difference is reported.

## Licence

Apache 2.0, like the model. Copyright 2026 William White.
