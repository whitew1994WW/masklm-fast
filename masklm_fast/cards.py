"""Cards (what to find), results (what comes back), and the request row the decoder reads. The same card format as the masklm package of the
model repository; its own Card and Field objects are accepted too."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .text import sentence_units

GROUPINGS = ("mentions", "instances", "single")
GRANULARITIES = ("word", "span", "sentence")
EXPANDS = ("token", "word", "word_plus", "whole_token")


class CardError(ValueError):
    """A card the model cannot take."""


def _check_strings(who: str, what: str, v) -> None:
    if v is not None and not (isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v)):
        raise CardError(f"{who}: {what} must be a list of strings")


@dataclass
class Field:
    """One named value of a record card: a span of the text.

    conditions: rules in plain words. examples: short example strings. expand: how a value grows to whole words (see Card).
    required: a record without this value is dropped, or the value is filled with the best guess (marked low_conf) on a one-record card.
    cardinality: 'one'; list fields ('many') are not supported by this model."""
    name: str
    description: str = ""
    cardinality: str = "one"
    conditions: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    expand: str | None = None
    required: bool | None = None

    def validate(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise CardError("a field needs a name")
        who = f"field {self.name!r}"
        if self.cardinality == "many":
            raise CardError(f"{who}: list fields (cardinality 'many') are not supported in this release; use cardinality 'one'")
        if self.cardinality != "one":
            raise CardError(f"{who}: cardinality must be 'one'")
        if self.expand not in (None, *EXPANDS):
            raise CardError(f"{who}: expand must be one of {', '.join(EXPANDS)}")
        _check_strings(who, "conditions", self.conditions)
        _check_strings(who, "examples", self.examples)


@dataclass
class Card:
    """One thing to find. The model reads the name and the description, so the wording matters.

    grouping: 'mentions' (every occurrence is one object), 'instances' (one object per distinct thing; with `fields` one record per thing),
    'single' (the one best value). Default: 'instances' when the card has fields, else 'mentions'.
    granularity: 'word' / 'span' (default), or 'sentence' (objects are whole sentences).
    conditions: rules in plain words, one per entry ('only amounts in euro'; 'not the court').
    examples: short example strings.
    max_count: keep at most k objects of the card, the most confident ones.
    max_records / max_records_mode: the text holds one record of this card (max_records=1); its fragments are merged ('merge', the default)
    or the best one is kept ('argmax').
    may_overlap: this card's objects may share words with other cards' objects.
    fields_distinct: the values of a record's fields are always different (a subject and an object, say).
    expand: how spans grow to whole words: 'token', 'word', 'word_plus' (keeps 1,250.00 or 2025-01-05 whole), 'whole_token' (and
    ada@example.org)."""
    name: str
    description: str = ""
    grouping: str | None = None
    granularity: str | None = None
    conditions: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    fields: list[Field] = field(default_factory=list)
    max_count: int | None = None
    max_records: int | None = None
    max_records_mode: str | None = None
    may_overlap: bool = False
    fields_distinct: bool | None = None
    expand: str | None = None

    def validate(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise CardError("a card needs a name")
        who = f"card {self.name!r}"
        if self.grouping not in (None, *GROUPINGS):
            raise CardError(f"{who}: grouping must be one of {', '.join(GROUPINGS)}")
        if self.granularity not in (None, *GRANULARITIES):
            raise CardError(f"{who}: granularity must be one of {', '.join(GRANULARITIES)}")
        if self.expand not in (None, *EXPANDS):
            raise CardError(f"{who}: expand must be one of {', '.join(EXPANDS)}")
        for k in ("max_count", "max_records"):
            v = getattr(self, k)
            if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
                raise CardError(f"{who}: {k} must be a whole number of at least 1")
        if self.max_records_mode not in (None, "merge", "argmax"):
            raise CardError(f"{who}: max_records_mode must be merge or argmax")
        _check_strings(who, "conditions", self.conditions)
        _check_strings(who, "examples", self.examples)
        for f in self.fields:
            f.validate()
        if len({f.name for f in self.fields}) != len(self.fields):
            raise CardError(f"{who}: field names must be unique")


@dataclass
class Span:
    start: int
    end: int
    text: str


@dataclass
class FieldResult:
    """One field of a record. text / span: the value, None when the text does not state it. low_conf: a required value filled with the best guess."""
    text: str | None
    span: tuple[int, int] | None
    valid: bool
    confidence: float
    values: list[dict] | None = None
    instances: list[tuple[int, int]] | None = None
    low_conf: bool = False


@dataclass
class Extraction:
    """One object found. type: the card's name; spans: its pieces of the text (text[start:end] == span.text); confidence: 0 to 1;
    fields: the values of a record."""
    type: str
    spans: list[Span]
    confidence: float
    fields: dict[str, FieldResult] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.spans[0].text if self.spans else ""

    @property
    def is_record(self) -> bool:
        return bool(self.fields)

    def to_dict(self) -> dict:
        d = {"type": self.type, "text": self.text, "confidence": self.confidence, "spans": [asdict(s) for s in self.spans]}
        if self.fields:
            d["fields"] = {k: asdict(v) for k, v in self.fields.items()}
        if self.extra:
            d["extra"] = self.extra
        return d


@dataclass
class Result:
    """The answer for one text: the objects in text order. truncated: part of the text did not fit and was not read."""
    objects: list[Extraction]
    doc_tokens: int = 0
    truncated: bool = False
    warnings: list[str] = field(default_factory=list)

    def __iter__(self):
        return iter(self.objects)

    def __len__(self):
        return len(self.objects)

    def of_type(self, name: str) -> list[Extraction]:
        return [o for o in self.objects if o.type == name]

    def to_dict(self) -> dict:
        return {"objects": [o.to_dict() for o in self.objects], "doc_tokens": self.doc_tokens, "truncated": self.truncated, "warnings": self.warnings}


# ------------------------------------------------------------------ cards -> the request row
def _with_examples(description: str, examples) -> str:
    """the description followed by ', e.g. "a", "b".' """
    ex = list(dict.fromkeys(x for x in (str(x).strip() for x in examples or []) if x and '"' not in x))
    if not ex:
        return description or ""
    tail = ", ".join(f'"{x}"' for x in ex) + "."
    base = (description or "").rstrip()
    base = base[:-1].rstrip() if base.endswith(".") else base
    return f"{base}, e.g. {tail}" if base else f"e.g. {tail}"


def _card_row(c) -> dict:
    out = {"name": c.name, "description": c.description if c.granularity == "sentence" else _with_examples(c.description, c.examples),
           "grouping": c.grouping or ("instances" if c.fields else "mentions")}
    if c.conditions:
        out["include"] = list(c.conditions)
    if c.granularity == "sentence":
        out["granularity"] = "sentence"
    for k in ("fields_distinct", "expand", "max_records", "may_overlap"):
        if getattr(c, k):
            out[k] = getattr(c, k)
    if c.max_records and c.max_records_mode:
        out["max_records_mode"] = c.max_records_mode
    return out


def _field_row(f, card: str) -> dict:
    out = {"name": f.name, "description": _with_examples(f.description, f.examples), "types": [card], "cardinality": f.cardinality}
    if f.conditions:
        out["include"] = list(f.conditions)
    if f.expand:
        out["expand"] = f.expand
    if f.required is not None:
        out["required"] = bool(f.required)
    return out


def build_row(text: str, cards, *, allow_overlap: bool = False) -> dict:
    """One text and its cards as the decoder reads them: {"text", "types", "fields", "no_overlap", "units"}."""
    if not isinstance(cards, (list, tuple)) or not cards:
        raise CardError("give at least one card")
    for c in cards:
        c.validate()
    if len({c.name for c in cards}) != len(cards):
        raise CardError("card names must be unique")
    fields: dict[str, dict] = {}
    for c in cards:
        for f in c.fields:
            w = _field_row(f, c.name)
            prev = fields.setdefault(f.name, w)
            if prev is not w:
                if dict(prev, types=0) != dict(w, types=0):
                    raise CardError(f"field {f.name!r} is declared on two cards with different definitions; rename one")
                prev["types"].append(c.name)
    units = [list(u) for u in sentence_units(text)] if any(c.granularity == "sentence" for c in cards) else []
    return {"text": text, "types": [_card_row(c) for c in cards], "fields": list(fields.values()), "no_overlap": not allow_overlap, "units": units}


# ------------------------------------------------------------------ decoded objects -> the result
EXTRA = ("n_alt", "n_frag", "merged", "record_score", "top_share", "low_conf", "low_conf_fields", "windows")


def _field_result(text: str, v: dict) -> FieldResult:
    span = tuple(v["value"]["span"]) if v.get("value") else None
    r = FieldResult(text=text[span[0]:span[1]] if span else None, span=span, valid=bool(v.get("valid")) and span is not None,
                    confidence=float(v.get("p_valid", 0.0)), low_conf=bool(v.get("low_conf")))
    if isinstance(v.get("values"), list):
        r.values = [{"text": x["text"], "span": tuple(x["span"]), "instances": [tuple(i) for i in x["instances"]]} for x in v["values"]]
    return r


def to_result(text: str, cards, raw: dict, *, min_confidence: float | None = None) -> Result:
    objs = []
    for p in raw["predicted"]:
        spans = [Span(a, b, text[a:b]) for a, b in p["spans"] if 0 <= a < b <= len(text)]
        if spans:
            objs.append(Extraction(type=p["type"], spans=spans, confidence=float(p["p"]), fields={k: _field_result(text, v) for k, v in p["fields"].items()},
                                   extra={k: p[k] for k in EXTRA if k in p}))
    objs = _across_windows(objs, {c.name: c for c in cards})
    if min_confidence is not None:
        objs = [o for o in objs if o.confidence >= min_confidence]
    objs.sort(key=lambda o: (o.spans[0].start, o.spans[0].end, o.type))
    cut = bool(raw["truncated"]) or bool(raw.get("window_truncated"))
    return Result(objects=objs, doc_tokens=int(raw["doc_tokens"]), truncated=cut,
                  warnings=["the text was longer than the model's context after the cards: part of it was not read"] if cut else [])


def _across_windows(objs: list[Extraction], by: dict) -> list[Extraction]:
    """What only holds for the whole text: one object for a 'single' card, one per distinct string for an 'instances' card without fields, and
    max_count."""
    key = lambda s: re.sub(r"\s+", " ", s.strip().lower())
    out, best, seen = [], {}, {}
    for o in objs:
        c = by[o.type]
        g = c.grouping or ("instances" if c.fields else "mentions")
        if g == "single":
            if o.type not in best or o.confidence > best[o.type].confidence:
                best[o.type] = o
        elif g == "instances" and not c.fields:
            k = (o.type, tuple(sorted({key(s.text) for s in o.spans})))
            s = seen.setdefault(k, o)
            if s is o:
                out.append(o)
            else:
                s.spans = sorted({(m.start, m.end): m for m in s.spans + o.spans}.values(), key=lambda m: m.start)
                s.confidence = max(s.confidence, o.confidence)
        else:
            out.append(o)
    out += best.values()
    for name, c in by.items():
        if c.max_count:
            drop = {id(o) for o in sorted((o for o in out if o.type == name), key=lambda o: -o.confidence)[c.max_count:]}
            out = [o for o in out if id(o) not in drop]
    return out
