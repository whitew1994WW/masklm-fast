"""MaskLM on ONNX Runtime: text and cards in, objects out. Needs onnxruntime, numpy and tokenizers, nothing else."""
from __future__ import annotations

import json
import os
import threading

import numpy as np

from . import rules
from .cards import Result, build_row, to_result
from .decode import decode, join_readings, join_windows, to_characters
from .graph_io import OUTPUTS
from .sequence import Encoder, overlap_rows, sub_row, window_row

FILES = ("config.json", "tokenizer.json", "model.onnx", "backbone.onnx.data", "heads.onnx.data")
# Which cards are read together: "default" reads the text once per card (cards whose names share a word together), "fast" up to 12 cards at once.
PROFILES = {"default": {"per_pass": 1, "related": True}, "fast": {"per_pass": 12, "related": False}}
THRESHOLD = 0.4


class MaskLM:
    """Made by masklm_fast.load(); then model.extract(text, cards)."""

    def __init__(self, folder: str, *, threads: int | None = None, profile: str | None = None, providers: list | None = None):
        import onnxruntime as ort
        missing = [f for f in FILES if not os.path.exists(os.path.join(folder, f))]
        if missing:
            raise FileNotFoundError(f"{folder} is not a complete model folder: {', '.join(missing)} missing")
        self.profile = profile or "default"
        if self.profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}; choose one of {', '.join(PROFILES)}")
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        self.folder, self.threads = folder, threads or min(8, os.cpu_count() or 1)
        self.encoder = Encoder(os.path.join(folder, "tokenizer.json"), int(self.config["max_len"]), int(self.config["max_prefix"]))
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        self.session = ort.InferenceSession(os.path.join(folder, "model.onnx"), so, providers=providers or ["CPUExecutionProvider"])
        self._lock = threading.Lock()

    def extract(self, text: str, cards, *, threshold: float | None = None, min_confidence: float | None = None, allow_overlap: bool = False,
                postprocess=True) -> Result:
        """The objects of `cards` in `text`. threshold: how sure the model must be to report an object (default 0.4; lower finds more).
        min_confidence: drop objects below it afterwards. allow_overlap: objects of different cards may share words. postprocess: True, False,
        or a list of rule names (masklm_fast/rules.py)."""
        return self.extract_batch([text], cards, threshold=threshold, min_confidence=min_confidence, allow_overlap=allow_overlap, postprocess=postprocess)[0]

    def extract_batch(self, texts, cards, *, threshold: float | None = None, min_confidence: float | None = None, allow_overlap: bool = False,
                      postprocess=True) -> list[Result]:
        """extract for several texts with the same cards; the texts are read one after the other."""
        use, cards = rules.chosen_rules(postprocess), list(cards)
        if isinstance(texts, str) or not all(isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings")
        out = []
        for t in texts:
            row = build_row(t, cards, allow_overlap=allow_overlap)
            if t.strip():
                out.append(to_result(t, cards, rules.apply(row, self.decode_row(row, threshold), use), min_confidence=min_confidence))
            else:
                out.append(Result(objects=[], warnings=["empty text"]))
        return out

    def decode_row(self, row: dict, threshold: float | None = None) -> dict:
        """the objects of one request row (cards.build_row) before post-processing"""
        threshold = THRESHOLD if threshold is None else float(threshold)
        with self._lock:
            try:
                parts = []
                for r in overlap_rows(row):
                    windows = self.encoder.windows(r)
                    if len(windows) == 1:
                        parts.append(self._read(r, threshold))
                    else:
                        parts.append(join_windows([self._read(window_row(r, a, b), threshold) for a, b in windows], r, windows,
                                                  len(self.encoder.encode(r["text"])[0])))
            finally:
                self.encoder.forget()
        out = parts[0]
        for p in parts[1:]:
            out = dict(out, predicted=out["predicted"] + p["predicted"], truncated=out["truncated"] or p["truncated"])
        return out

    def _read(self, row: dict, threshold: float) -> dict:
        """one text or window: one reading per group of cards, joined"""
        plan = self.encoder.plan(row, **PROFILES[self.profile])
        if len(plan) == 1:
            it = self.encoder.item(row)
            return to_characters(decode(self.run(it, threshold), it), it)
        items, objs = [], []
        for g in plan:
            items.append(self.encoder.item(sub_row(row, g)))
            objs.append(decode(self.run(items[-1], threshold), items[-1]))
        whole = self.encoder.whole(row, items)
        return to_characters(join_readings(plan, objs, len(whole.off), same_card=self.profile == "fast"), whole)

    def run(self, item, threshold: float) -> dict:
        """model.onnx on one reading -> its outputs by name"""
        feeds = dict(self.encoder.feeds(item), threshold=np.asarray(threshold, dtype=np.float32))
        return dict(zip(OUTPUTS, self.session.run(list(OUTPUTS), feeds)))

    def info(self) -> dict:
        from . import __version__
        return {"masklm_fast": __version__, "model": self.config.get("name"), "folder": self.folder, "profile": self.profile, "threads": self.threads,
                "providers": self.session.get_providers(), "max_len": self.encoder.max_len, "backbone": self.config.get("backbone"),
                "backbone_revision": self.config.get("backbone_revision")}
