"""Records: the values of a record's fields from the model's start, end and null logits, and the rules of cards with max_records or required
fields."""
from __future__ import annotations

import math

import numpy as np

from .sequence import applies
from .text import expand_run

MAX_VALUE_TOKENS = 128
TOP_STARTS = 12
NOT_STATED = 0.5         # a field is blank when the null option has at least this probability
NEXT_VALUE = 0.3         # further values of a list field, relative to the best one's start probability
# A required field the model left blank may take its best candidate if its name says it holds an amount. The first family whose word a
# field's name contains decides.
FAMILIES = (("identity", "name|event word|description|row label|labels|citation|task|programme"), ("date", "date|inception|year|period"),
            ("amount", "price|total|quantity|count|tax|cash|change|subtotal|charge|amount|dose|item_count"))


def _overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _log(p: float) -> float:
    return math.log(max(float(p), 1e-12))


def _logsumexp(x) -> np.float32:
    m = x.max()
    return m + np.log(np.exp(x - m).sum())


def field_expand(f: dict, t: dict) -> str | None:
    """how a field's value grows to whole words: its own setting, else the card's word_plus or whole_token"""
    e = t.get("expand") if t.get("granularity") != "sentence" and t.get("expand") in ("word_plus", "whole_token") else None
    e = f.get("expand") or e
    return None if e == "token" else e


def with_values(mask, fields: dict):
    """a record covers the tokens of its values"""
    m = mask.copy()
    for d in fields.values():
        if d["valid"]:
            for v in d["values"]:
                m[v["value"][0]:v["value"][1]] = True
    return m


def decode_fields(out: dict, s: int, row: dict, card: int) -> dict:
    """Field values of object s: {"value": [start, end) or None, "valid", "p_valid", "values", "peak_logit", "_cands"} by field name. The surest
    field chooses first and no two fields share a token."""
    name = row["types"][card]["name"]
    cells = []
    for j, f in enumerate(row["fields"]):
        if not applies(f, name):
            continue
        null = out["field_null"][s, j]
        start, end = (x[s, j] - _logsumexp(np.append(x[s, j], null)) for x in (out["field_start"], out["field_end"]))
        p_null = 0.5 * sum(float(np.exp(null - _logsumexp(np.append(x[s, j], null)))) for x in (out["field_start"], out["field_end"]))
        cells.append({"name": f["name"], "p": 1.0 - p_null, "start": start, "cands": _candidates(start, end), "many": f.get("cardinality") == "many"})
    taken, found = [], {}
    for c in sorted(cells, key=lambda c: -(c["cands"][0][0] if c["cands"] else -1e9)):
        chosen = []
        if c["p"] > NOT_STATED:
            pool = [x for x in c["cands"] if not any(_overlap(x[1:], t) for t in taken)]
            chosen = pool[:1]
            if chosen and c["many"]:
                floor = NEXT_VALUE * math.exp(float(c["start"][chosen[0][1]]))
                for x in pool[1:]:
                    if math.exp(float(c["start"][x[1]])) >= floor and not any(_overlap(x[1:], y[1:]) for y in chosen):
                        chosen.append(x)
        taken += [x[1:] for x in chosen]
        d = {"value": [chosen[0][1], chosen[0][2]] if chosen else None, "valid": bool(chosen), "p_valid": float(c["p"]),
             "values": [{"value": [a, b], "score": sc} for sc, a, b in chosen], "_cands": c["cands"][:6]}
        if chosen:
            d["peak_logit"] = chosen[0][0]
        found[c["name"]] = d
    return {f["name"]: found[f["name"]] for f in row["fields"] if f["name"] in found}


def _candidates(start, end) -> list[tuple[float, int, int]]:
    """(log probability, first token, end) for the best starts, each with its best end"""
    k = min(TOP_STARTS, len(start))
    if k <= 0:
        return []
    out = []
    for s in np.argpartition(-start, k - 1)[:k]:
        s = int(s)
        e = s + int(np.argmax(end[s:s + MAX_VALUE_TOKENS]))
        out.append((float(start[s] + end[e]), s, e + 1))
    return sorted(out, key=lambda x: -x[0])


# ------------------------------------------------------------------ max_records and required
def apply(objs: list[dict], row: dict, off) -> list[dict]:
    """A card with max_records keeps that many records: with 1, the fragments merged into one (max_records_mode "merge", the default) or the best
    record ("argmax"). A card without max_records drops records that lack a required value."""
    by = {}
    for i, o in enumerate(objs):
        by.setdefault(o["type"], []).append(i)
    drop, merged = set(), {}
    for c, idx in by.items():
        t = row["types"][c]
        need = [f for f in row["fields"] if f.get("required") and applies(f, t["name"])]
        names = {f["name"] for f in need}
        limit = t.get("max_records")
        if not limit:
            drop.update(i for i in idx if any(not objs[i]["fields"].get(n, {}).get("valid") for n in names))
        elif limit == 1 and (t.get("max_records_mode") or "merge") == "merge":
            new = _merge([objs[i] for i in idx], row, t, need, off)
            drop.update(idx if new is None else idx[1:])
            merged[idx[0]] = new
        else:
            scored = sorted(((s, i) for i in idx if (s := _score(objs[i], names)) > -math.inf), key=lambda x: (-x[0], x[1]))
            drop.update(set(idx) - {i for _, i in scored[:limit]})
            for rank, (s, i) in enumerate(scored[:limit]):
                o = objs[i]
                o["record_score"] = round(s, 6)
                if rank == 0:
                    o["n_alt"] = len(idx) - 1
                    o["top_share"] = round(1 / sum(math.exp(x - s) for x, _ in scored), 6)
                _fill(o, need, t, row["text"], off)
    return [merged.get(i, o) for i, o in enumerate(objs) if i not in drop]


def _score(o: dict, required) -> float:
    """log probability of a record: the object's, and for each field that of its best value, or of being blank if that is likelier"""
    s = _log(o["p"])
    for n, d in o["fields"].items():
        best = d["_cands"][0][0] if d["_cands"] else None
        if n in required:
            s += best if best is not None else -math.inf
        else:
            p = math.exp(best) if best is not None else 0.0
            s += _log(max(p, 1.0 - p))
    return s


def _fill(o: dict, need: list[dict], t: dict, text: str, off, pools: dict | None = None) -> None:
    """blank required amounts take the best candidate that shares no token with a value the record already holds"""
    fields = o["fields"]
    taken = [tuple(v["value"]) for d in fields.values() if d["valid"] for v in d["values"]]
    done = []
    for f in need:
        d = fields.get(f["name"])
        family = next((k for k, words in FAMILIES if any(w in f["name"].lower() for w in words.split("|"))), None)
        if d is None or d["valid"] or family != "amount":
            continue
        pick = next((c for c in (d["_cands"] if pools is None else pools[f["name"]]) if not any(_overlap(c[1:], x) for x in taken)), None)
        if pick is None:
            continue
        v, mode = [pick[1], pick[2]], field_expand(f, t)
        if mode:
            v = expand_run(v, text, off, mode)
        d.update(value=v, valid=True, values=[{"value": v, "score": pick[0]}], low_conf=True)
        taken.append(tuple(v))
        done.append(f["name"])
    if done:
        o.update(low_conf=True, low_conf_fields=done, mask=with_values(o["mask"], fields))


def _merge(recs: list[dict], row: dict, t: dict, need: list[dict], off) -> dict | None:
    """One record from a card's fragments: each field takes its best value over all of them (object times value probability), the surest field
    first, and no two fields share a token."""
    fields = [f for f in row["fields"] if applies(f, t["name"])]
    pools = {}
    for f in fields:
        pool = []
        for k, o in enumerate(recs):
            d = o["fields"].get(f["name"])
            if d and d["valid"]:
                pool += [(_log(o["p"]) + v["score"], k, tuple(v["value"]), v) for v in d["values"]]
        pools[f["name"]] = sorted(pool, key=lambda x: (-x[0], x[1], x[2]))
    taken, chosen = [], {}
    for f in sorted(fields, key=lambda f: -(pools[f["name"]][0][0] if pools[f["name"]] else -1e18)):
        pool = [x for x in pools[f["name"]] if not any(_overlap(x[2], a) for a in taken)]
        if not pool:
            continue
        pick = pool[:1]
        if f.get("cardinality") == "many":
            for x in pool[1:]:
                if x[0] >= pool[0][0] + math.log(NEXT_VALUE) and not any(_overlap(x[2], y[2]) for y in pick):
                    pick.append(x)
        chosen[f["name"]] = pick
        taken += [x[2] for x in pick]
    source = [pick[0][1] for pick in chosen.values()]   # the fragment each field's best value comes from
    p = lambda k: recs[k]["p"]
    count = {k: source.count(k) for k in source}
    base = recs[max(count, key=lambda k: (count[k], p(k)))] if count else max(recs, key=lambda o: o["p"])
    o = dict(base, p=max((p(k) for k in count), default=base["p"]), fields={})
    score = _log(o["p"])
    for f in fields:
        n = f["name"]
        pick = chosen.get(n)
        if pick:
            vals = [dict(x[3]) for x in pick]
            o["fields"][n] = dict(recs[pick[0][1]]["fields"][n], valid=True, value=list(vals[0]["value"]), values=vals)
            q = math.exp(min(vals[0]["score"], 0.0))
            score += _log(max(q, 1.0 - q))
        elif n in base["fields"]:
            o["fields"][n] = dict(base["fields"][n], valid=False, value=None, values=[])
    used = {x[1] for pick in chosen.values() for x in pick}
    if used:
        o["anchor"] = min(recs[k]["anchor"] for k in used)
    o["mask"] = with_values(np.zeros(len(base["mask"]), dtype=bool), o["fields"])
    o.update(record_score=round(score, 6), n_alt=len(recs) - 1, n_frag=len(recs), merged=True)
    shares = [s for s in (_score(r, {f["name"] for f in need}) for r in recs) if s > -math.inf]
    if shares:
        o["top_share"] = round(1 / sum(math.exp(s - max(shares)) for s in shares), 6)
    if need:
        cands = {f["name"]: sorted(((_log(r["p"]) + c[0], c[1], c[2]) for r in recs for c in r["fields"].get(f["name"], {}).get("_cands", [])), key=lambda c: -c[0])
                 for f in need}
        _fill(o, need, t, row["text"], off, cands)
    return o if o["mask"].any() else None
