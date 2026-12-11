"""From a request row to the model's inputs: the cards written as a token prefix, the text's tokens, which cards are read together, and the
windows of a text longer than the context."""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

import numpy as np

from .text import sentence_breaks, span_mask

GROUPING_ID = {"instances": 0, "mentions": 1, "single": 2}
GRANULARITY_ID = {"span": 1, "sentence": 2}
CARDINALITY_CUE = {"one": " (one value)", "many": " (all values)"}
MARKS = {"card": "<|type|>", "field": "<|field|>", "query": "<|fq|>", "rule": "<|rule|>", "text": "<|doc|>", "end": "<|im_end|>"}


def applies(f: dict, card: str) -> bool:
    return not f.get("types") or card in f["types"]


def sub_row(row: dict, idx) -> dict:
    """the row with only the cards `idx` and their fields"""
    types = [row["types"][i] for i in idx]
    names = {t["name"] for t in types}
    fields = []
    for f in row["fields"]:
        keep = [n for n in f.get("types") or [] if n in names]
        if keep or not f.get("types"):
            fields.append(dict(f, types=keep))
    return dict(row, types=types, fields=fields)


@dataclass
class Prefix:
    ids: list
    card_marks: list      # position of each card's marker token, -1 if cut
    card_ranges: list     # (first, end) of each card's tokens
    field_marks: list
    field_ranges: list


@dataclass
class Item:
    """one reading of the text: some cards of a row and the text's tokens"""
    row: dict
    off: np.ndarray       # (L, 2) start and end character of each text token
    truncated: bool
    ids: list | None = None
    prefix: Prefix | None = None


class Encoder:
    def __init__(self, tokenizer_file: str, max_len: int, max_prefix: int):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tokenizer_file)
        self.max_len, self.max_prefix = max_len, max_prefix
        self.ids = {k: self.tok.token_to_id(v) for k, v in MARKS.items()}
        missing = [MARKS[k] for k, v in self.ids.items() if v is None]
        if missing:
            raise ValueError(f"{tokenizer_file} lacks the model's tokens {', '.join(missing)}")
        self.memo = {}

    def forget(self) -> None:
        """drop the tokenised strings of the last request"""
        self.memo = {}

    def encode(self, s: str):
        """(token ids, offsets) of a string; a string is tokenised once per request"""
        r = self.memo.get(s)
        if r is None:
            e = self.tok.encode(s, add_special_tokens=False)
            r = self.memo[s] = (e.ids, np.array(e.offsets, dtype=np.int64).reshape(-1, 2))
        return r

    # -------------------------------------------------------------- the prefix
    def prefix(self, row: dict, limit: int | None) -> Prefix:
        """Every card as marker + "name: description. Conditions: a; b." and every field as marker + query token + "[card] name (one value):
        description. ...". Above `limit` tokens (None: no limit) conditions go first, the last card's first, then descriptions; what is
        still too long is cut."""
        parts = [[t["name"], f"{t['name']}: {t['description']}" if t.get("description") else t["name"], list(t.get("include") or [])] for t in row["types"]]
        for f in row["fields"]:
            head = (f"[{', '.join(f['types'])}] " if f.get("types") else "") + f["name"] + CARDINALITY_CUE.get(f.get("cardinality"), "")
            parts.append([head, f"{head}: {f['description']}" if f.get("description") else head, list(f.get("include") or [])])
        n_cards = len(row["types"])
        enc = lambda k: ([self.ids["query"]] if k >= n_cards else []) + self.encode(_card_text(parts[k][1], parts[k][2]))[0]
        ids = [enc(k) for k in range(len(parts))]
        rule = [self.ids["rule"], *self.encode("objects do not share tokens")[0]] if row["no_overlap"] else []
        over = sum(1 + len(x) for x in ids) + len(rule) + 1 - (limit or 10 ** 9)
        if over > 0:
            for k in range(len(parts) - 1, -1, -1):
                while over > 0 and parts[k][2]:
                    parts[k][2].pop()
                    new = enc(k)
                    over -= len(ids[k]) - len(new)
                    ids[k] = new
            for k in range(len(parts) - 1, -1, -1):
                if over > 0 and parts[k][1] != parts[k][0]:
                    parts[k][1] = parts[k][0]
                    new = enc(k)
                    over -= len(ids[k]) - len(new)
                    ids[k] = new
        out, marks, ranges = [], [], []
        for k, x in enumerate(ids):
            marks.append(len(out))
            out += [self.ids["card" if k < n_cards else "field"], *x]
            ranges.append((marks[-1] + 1, len(out)))
        out += rule + [self.ids["text"]]
        if limit and len(out) > limit:
            last = limit - 1
            out = out[:last] + [self.ids["text"]]
            ranges = [(min(a, last), min(b, last)) for a, b in ranges]
            marks = [p if p < last else -1 for p in marks]
        return Prefix(out, marks[:n_cards], ranges[:n_cards], marks[n_cards:], ranges[n_cards:])

    # -------------------------------------------------------------- one reading
    def item(self, row: dict) -> Item:
        p = self.prefix(row, self.max_prefix)
        ids, off = self.encode(row["text"])
        room = self.max_len - len(p.ids) - 1
        return Item(row, off[:room], len(ids) > room, p.ids + ids[:room] + [self.ids["end"]], p)

    def whole(self, row: dict, items) -> Item:
        """what the objects of a row's several readings are joined on: all its cards, and as much text as the longest reading holds"""
        return Item(row, max((it.off for it in items), key=len), any(it.truncated for it in items))

    def feeds(self, it: Item) -> dict:
        """the inputs of model.onnx (masklm_fast/graph.py, INPUTS) except the threshold"""
        row, p, off = it.row, it.prefix, it.off
        T, L, C, F = len(it.ids), len(off), len(row["types"]), len(row["fields"])
        knobs = np.full((T, 3), -1, dtype=np.int64)
        for t, m in zip(row["types"], p.card_marks):
            if m >= 0:
                one_record = t.get("max_records") == 1 and any(applies(f, t["name"]) for f in row["fields"])
                knobs[m] = GROUPING_ID[t.get("grouping") or "instances"], GRANULARITY_ID[t.get("granularity") or "span"], int(one_record)
        for m in p.field_marks:
            if m >= 0:
                knobs[m, 1] = GRANULARITY_ID["span"]
        sentence = np.array([t.get("granularity") == "sentence" for t in row["types"]])
        unit_ids = np.full(L, -1, dtype=np.int64)
        units = []
        if sentence.any():
            raw = np.full(L, -1, dtype=np.int64)
            for u, span in enumerate(row["units"]):
                raw[span_mask([span], off)] = u
            for n, u in enumerate(np.unique(raw[raw >= 0])):   # the units that hold a token, numbered from 0
                at = np.nonzero(raw == u)[0]
                unit_ids[at] = n
                units.append((at[0], at[-1]))
        is_unit = sentence if not sentence.all() else np.full(C, bool(units))
        cut = np.searchsorted(np.asarray(sentence_breaks(row["text"]), dtype=np.int64), off[:, 0], side="right") if L else np.zeros(0, np.int64)
        step = (cut[1:] != cut[:-1]) | (unit_ids[1:] != unit_ids[:-1])
        own = np.array([[applies(f, t["name"]) for t in row["types"]] for f in row["fields"]], dtype=np.int64).reshape(F, C)
        i64 = lambda x, *shape: np.asarray(x, dtype=np.int64).reshape(shape)
        return {"input_ids": i64(it.ids, 1, T), "knobs": knobs, "doc_start": np.asarray(len(p.ids), dtype=np.int64), "card_ranges": i64(p.card_ranges, C, 2),
                "card_is_unit": np.asarray(is_unit, dtype=bool), "field_pos": i64([a if b > a else -1 for a, b in p.field_ranges], F),
                "field_attend": (own @ own.T > 0) | np.eye(F, dtype=bool), "sentence_ids": np.concatenate([[0], np.cumsum(step)]).astype(np.int64)[:L],
                "units": i64(units or [(-1, -1)], -1, 2), "unit_ids": unit_ids}

    # -------------------------------------------------------------- which cards are read together
    def plan(self, row: dict, per_pass: int, related: bool) -> list[list[int]]:
        """Card indices of each reading. `related`: cards whose names share a word are read together (up to 12), every other card on its own
        or, with per_pass > 1, in groups. The prefix of a reading with several cards stays under 85 % of the limit."""
        T = len(row["types"])
        room = int(self.max_prefix * 0.85)
        fits = lambda g: len(self.prefix(sub_row(row, g), None).ids) <= room
        if T <= 1 or (T <= per_pass and len(self.prefix(row, None).ids) <= room):
            return [list(range(T))]
        groups, single = [], list(range(T))
        if related:
            single = []
            for g in _related([t["name"] for t in row["types"]]):
                for piece in (g[k:k + 12] for k in range(0, len(g), 12)):
                    if len(piece) > 1 and fits(piece):
                        groups.append(piece)
                    else:
                        single += piece
        cur = []
        for i in sorted(single):
            if cur and (len(cur) >= per_pass or not fits(cur + [i])):
                groups.append(cur)
                cur = []
            cur = cur + [i]
        return sorted(groups + ([cur] if cur else []), key=lambda g: g[0])

    # -------------------------------------------------------------- windows of a long text
    def windows(self, row: dict) -> list[tuple[int, int]]:
        """Character ranges that each fit the context behind the cards: overlapping by about a quarter, cut at sentence breaks if one is near."""
        text = row["text"]
        off = self.encode(text)[1]
        room = self.max_len - len(self.prefix(row, self.max_prefix).ids) - 1
        N = len(off)
        if N <= room:
            return [(0, len(text))]
        size = room - 8
        stride = min(3 * self.max_len // 4, size - 128)
        starts, breaks = off[:, 0].tolist(), sentence_breaks(text)
        last_break = lambda c: breaks[k] if (k := bisect.bisect_right(breaks, c) - 1) >= 0 else -1
        out, i = [], 0
        while True:
            j, a = min(i + size, N), starts[i] if i else 0
            if j >= N:
                return out + [(a, len(text))]
            end = int(off[j - 1, 1])
            b = last_break(end)
            out.append((a, b if b > a and b >= starts[min(i + stride + 32, j - 1)] else end))
            nxt = starts[min(i + stride, N - 1)]
            b = last_break(nxt)
            i = max(bisect.bisect_left(starts, b if b > a else nxt), i + 1)


def window_row(row: dict, a: int, b: int) -> dict:
    return dict(row, text=row["text"][a:b], units=[[max(s, a) - a, min(e, b) - a] for s, e in row["units"] if s < b and e > a])


def overlap_rows(row: dict) -> list[dict]:
    """A row with may_overlap cards is read twice: the other cards (their objects share no tokens), then the may_overlap cards."""
    may = [i for i, t in enumerate(row["types"]) if t.get("may_overlap")]
    rest = [i for i in range(len(row["types"])) if i not in may]
    if not may:
        return [row]
    if not rest or not row["no_overlap"]:
        return [dict(row, no_overlap=False)]
    both = lambda idx: {t["name"] for t in (row["types"][i] for i in idx)}
    out = []
    for idx, no_overlap in ((rest, True), (may, False)):
        fields = [f for f in row["fields"] if not f.get("types") or both(idx) & set(f["types"])]
        out.append(dict(row, types=[row["types"][i] for i in idx], fields=fields, no_overlap=no_overlap))
    return out


def _card_text(base: str, conditions) -> str:
    rules = [x for x in (re.sub(r"[.?!]+$", "", str(c).strip()) for c in conditions) if x]
    if not rules:
        return base
    base = re.sub(r"[.]{2,}$", ".", base.rstrip())
    return base + (" " if base[-1:] in ".?!" else ". ") + "Conditions: " + "; ".join(rules) + "."


_COMMON = frozenset("the and for with any all other its per from into than that this not are was each one name names".split())


def _related(names) -> list[list[int]]:
    """groups of cards linked by a shared word of three letters or more"""
    words = [{w for w in re.findall(r"[a-z]+", n.lower()) if len(w) >= 3 and w not in _COMMON} for n in names]
    group = list(range(len(names)))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if words[i] & words[j] and group[i] != group[j]:
                group = [group[i] if g == group[j] else g for g in group]
    return sorted(([k for k, g in enumerate(group) if g == v] for v in set(group)), key=lambda g: g[0])
