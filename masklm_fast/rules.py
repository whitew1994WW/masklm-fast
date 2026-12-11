"""Nine fixed rules applied to the decoded objects, on by default; the model's reported numbers are computed after them. They read only the
text, the cards and the model's own scores.

  no_overlap     objects of different cards share no character (unless allowed): of two that do, the surer one stays. Records are left alone.
  one_string     the object of a "single" card keeps one string, the longest, if its spans hold several.
  exclusive      a record is dropped when more than half of its values lie on values of a surer record.
  split_lists    the value of a list field is cut into its items.
  no_reuse       a value that two records of a card hold in the same field stays with the one whose field score is higher, unless that leaves
                 the other record empty.
  field_cut      a value with a field score below -3 is removed; a record without values is dropped.
  blank_cut      a value ends at the first blank line.
  dedupe         a record with the same values as a surer record is dropped.
  dedupe_subset  so is a record whose values all are among those of a surer record.

no_reuse and field_cut leave pair cards alone: fields_distinct and exactly two fields, where a record is its pair of values."""
from __future__ import annotations

import copy
import re
import unicodedata

from .sequence import applies

RULES = ("no_overlap", "one_string", "exclusive", "split_lists", "no_reuse", "field_cut", "blank_cut", "dedupe", "dedupe_subset")
MIN_P = 0.4
MIN_FIELD_SCORE = -3.0


def chosen_rules(which) -> tuple:
    """True: all; False or None: none; or a list of rule names. The order is always that of RULES."""
    if which is True:
        return RULES
    bad = set(which or ()) - set(RULES)
    if bad:
        raise ValueError(f"unknown post-processing rule(s) {sorted(bad)}; rules: {', '.join(RULES)}")
    return tuple(r for r in RULES if r in set(which or ()))


def normal(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"[\$£€]|\b(?:usd|eur|gbp)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip().strip(" .,;:!?()[]{}\"'*#").strip()


def _overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


class _Row:
    """what the rules ask about the cards"""

    def __init__(self, row: dict):
        self.text, self.no_overlap = row["text"], row["no_overlap"]
        self.cards = {t["name"]: t for t in row["types"]}
        self.fields = {n: [f for f in row["fields"] if applies(f, n)] for n in self.cards}

    def is_single(self, card: str) -> bool:
        return self.cards[card].get("grouping") == "single" and not self.fields[card]

    def several_records(self, card: str) -> bool:
        return any(f["name"] != "name" for f in self.fields[card]) and self.cards[card].get("max_records") != 1

    def is_pair(self, card: str) -> bool:
        fs = self.fields[card]
        return self.cards[card].get("fields_distinct") is True and len(fs) == 2 and all(f.get("cardinality", "one") == "one" for f in fs)


def apply(row: dict, raw: dict, rules=RULES) -> dict:
    """a decoded result {"predicted": [...]} -> a new one after the rules"""
    if not rules:
        return raw
    r = _Row(row)
    objs = []
    for p in raw["predicted"]:
        o = dict(p, fields={})   # "spans" of a field: where its value or values are
        for n, f in p["fields"].items():
            spans = [v["span"] for v in f["values"]] if "values" in f else [f["value"]["span"]] if f["value"] else []
            o["fields"][n] = dict(copy.deepcopy(f), spans=[list(s) for s in spans])
        objs.append(o)
    for name in rules:
        objs = _STEPS[name](r, objs)
    return dict(raw, predicted=[_back(r.text, o) for o in objs])


def _back(text: str, o: dict) -> dict:
    """the value and values of each field from its spans"""
    fields = {}
    for n, f in o["fields"].items():
        f = fields[n] = dict(f)
        spans = f.pop("spans")
        f["valid"] = bool(f["valid"] and spans)
        f["value"] = {"span": spans[0], "text": text[spans[0][0]:spans[0][1]]} if f["valid"] else None
        if "values" in f:
            known = {tuple(v["span"]): v for v in f["values"]}
            f["values"] = [known.get(tuple(s)) or {"text": text[s[0]:s[1]], "span": s, "instances": [s]} for s in spans] if f["valid"] else []
    return dict(o, fields=fields)


def _filled(o: dict) -> dict:
    return {n: f for n, f in o["fields"].items() if f["valid"] and f["spans"]}


def _by_confidence(objs):
    return sorted(range(len(objs)), key=lambda i: -objs[i]["p"])


def _no_overlap(r, objs):
    if not r.no_overlap:
        return objs
    kept, drop = [], set()
    for i in _by_confidence(objs):
        o = objs[i]
        if r.fields[o["type"]] or o["fields"]:
            continue
        if any(_overlap(a, b) for k in kept for a in o["spans"] for b in k["spans"]):
            drop.add(i)
        else:
            kept.append(o)
    return [o for i, o in enumerate(objs) if i not in drop]


def _one_string(r, objs):
    out = [o for o in objs if not r.is_single(o["type"])]
    for card in r.cards:
        mine = [o for o in objs if o["type"] == card and o["p"] >= MIN_P] if r.is_single(card) else []
        if not mine:
            continue
        best = max(mine, key=lambda o: o["p"])
        strings = [(normal(r.text[a:b]), a) for a, b in best["spans"]]
        strings = [x for x in strings if x[0]]
        if len({s for s, _ in strings}) > 1:
            keep = min(strings, key=lambda x: (-len(x[0]), x[1]))[0]
            best = dict(best, spans=[s for s in best["spans"] if normal(r.text[s[0]:s[1]]) == keep])
        out.append(best)
    return out


def _exclusive(r, objs):
    def score(o):
        s = [f["peak_logit"] for f in _filled(o).values() if "peak_logit" in f]
        return sum(s) / len(s) if s else float("-inf")
    drop = set()
    for card in r.cards:
        taken = []
        for i in sorted((i for i, o in enumerate(objs) if o["type"] == card and r.several_records(card)), key=lambda i: (-objs[i]["p"], -score(objs[i]), i)):
            vals = [f["spans"] for f in _filled(objs[i]).values()]
            if 2 * sum(any(_overlap(s, t) for s in v for t in taken) for v in vals) > len(vals):
                drop.add(i)
            else:
                taken += [s for v in vals for s in v]
    return [o for i, o in enumerate(objs) if i not in drop]


_LAST_FIRST = re.compile(r"^\s*[A-Z][\w'’.-]*,\s+[A-Z][\w'’.-]*\s*$")
_LIST_CUT = re.compile(r"\s*(?:\r?\n|;\s|\s/\s|,\s)\s*")
_AND = re.compile(r"\s+(?:and|or|&)\s+")


def list_items(text: str, a: int, b: int) -> list[list[int]]:
    """the items of the list text[a:b]: cut at ", ", "; ", " / ", line breaks and the last "and"; "Last, First" is one item"""
    seg = text[a:b]
    if _LAST_FIRST.match(seg):
        return [[a, b]]
    parts, pos = [], 0
    for m in _LIST_CUT.finditer(seg):
        parts.append((pos, m.start()))
        pos = m.end()
    parts = [(s, e) for s, e in parts + [(pos, len(seg))] if seg[s:e].strip(" ,;/")]
    if len(parts) >= 2:
        s, e = parts[-1]
        lead, m = re.match(r"(?:and|or|&)\s+", seg[s:e]), _AND.search(seg[s:e])
        if lead:
            parts[-1] = (s + lead.end(), e)
        elif m:
            parts[-1:] = [(s, s + m.start()), (s + m.end(), e)]
    else:   # two codes, e-mails or numbers; never plain words ("Smith and Sons")
        m = _AND.search(seg)
        code = lambda x: not re.search(r"\s", x) and re.search(r"[\d@#-]", x)
        if m and code(seg[:m.start()].strip()) and code(seg[m.end():].strip()):
            parts = [(0, m.start()), (m.end(), len(seg))]
    out = []
    for s, e in parts:
        s += len(seg[s:e]) - len(seg[s:e].lstrip(" \t\r\n,;/"))
        e = s + len(seg[s:e].rstrip(" \t\r\n,;/"))
        if e > s:
            out.append([a + s, a + e])
    return out or [[a, b]]


def _split_lists(r, objs):
    for o in objs:
        many = {f["name"] for f in r.fields[o["type"]] if f.get("cardinality") == "many"}
        for n, f in o["fields"].items():
            if n in many:
                items = [p for s in f["spans"] for p in list_items(r.text, *s)]
                if len(items) != len(f["spans"]):
                    f["spans"] = items
    return objs


def _no_reuse(r, objs):
    for card in r.cards:
        recs = [o for o in objs if o["type"] == card and o["fields"]]
        if len(recs) < 2 or r.is_pair(card):
            continue
        before = [copy.deepcopy(o["fields"]) for o in recs]
        for n in sorted({n for o in recs for n in o["fields"]}):
            held = [(j, s) for j, o in enumerate(recs) for s in o["fields"].get(n, {}).get("spans", [])]
            for j, s in held:
                users = sorted({k for k, t in held if _overlap(s, t)})
                if len(users) < 2:
                    continue
                win = max(users, key=lambda k: (recs[k]["fields"][n].get("peak_logit", -1e9), -k))
                for k in users:
                    f = recs[k]["fields"][n]
                    if k != win:
                        f["spans"] = [t for t in f["spans"] if not _overlap(t, s)]
                        f["valid"] = f["valid"] and bool(f["spans"])
        for o, fields in zip(recs, before):
            if not _filled(o):
                o["fields"] = fields
    return objs


def _field_cut(r, objs):
    out = []
    for o in objs:
        if o["fields"]:
            for f in o["fields"].values():
                if f["spans"] and f.get("peak_logit", 0.0) < MIN_FIELD_SCORE and not r.is_pair(o["type"]):
                    f.update(spans=[], valid=False)
            if not _filled(o):
                continue
        out.append(o)
    return out


def _blank_cut(r, objs):
    for o in objs:
        for f in o["fields"].values():
            for k, (a, b) in enumerate(f["spans"]):
                seg = r.text[a:b]
                lead = len(seg) - len(seg.lstrip())
                m = re.search(r"\n[ \t\r]*\n", seg.strip())
                if m:
                    f["spans"][k] = [a + lead, a + lead + m.start()]
    return objs


def _values(r, f) -> frozenset:
    return frozenset(normal(r.text[a:b]) for a, b in f["spans"]) - {""}


def _dedupe(r, objs):
    seen, drop = set(), set()
    for i in _by_confidence(objs):
        o = objs[i]
        key = (o["type"], tuple((n, _values(r, f) if f["valid"] else frozenset()) for n, f in sorted(o["fields"].items())))
        if any(v for _, v in key[1]):
            if key in seen:
                drop.add(i)
            seen.add(key)
    return [o for i, o in enumerate(objs) if i not in drop]


def _dedupe_subset(r, objs):
    kept, drop = [], set()
    for i in _by_confidence(objs):
        vals = {n: _values(r, f) for n, f in _filled(objs[i]).items()}
        if vals and any(c == objs[i]["type"] and all(n in k and k[n] == v for n, v in vals.items()) for c, k in kept):
            drop.add(i)
        elif vals:
            kept.append((objs[i]["type"], vals))
    return [o for i, o in enumerate(objs) if i not in drop]


_STEPS = dict(zip(RULES, (_no_overlap, _one_string, _exclusive, _split_lists, _no_reuse, _field_cut, _blank_cut, _dedupe, _dedupe_subset)))
