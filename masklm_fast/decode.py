"""From the model's outputs to objects: merge the model's slots that describe one object, read masks and field values, apply each card's
grouping, and join the readings and windows of one text. NumPy only."""
from __future__ import annotations

import collections
import math

import numpy as np

from . import records
from .sequence import Item, applies
from .text import char_spans, expand_mask, expand_run, finish_words, span_mask, token_runs, trim, value_key

SAME_OBJECT = 0.5        # two slots with a mean of pair probability and mask IoU above it are one object
SAME_READING = 0.5       # objects of two readings with a mask IoU of at least this are one object
DUPLICATE = 0.7          # ... of one reading whose cards may share tokens


def sigmoid(x):
    with np.errstate(over="ignore"):   # a very negative x: 1 / inf = 0
        return 1 / (1 + np.exp(-np.asarray(x, dtype=np.float32)))


def shared(m):
    """m: float32 masks (N, L) of 0 and 1 -> (N, N), how many tokens each two share. The same as m @ m.T, without NumPy's BLAS: that starts a thread
    per processor of the machine, and in a process held to a few of them (a container's CPU limit) this one line took half a minute."""
    return np.einsum("il,jl->ij", m, m)


# ------------------------------------------------------------------ one reading
def decode(out: dict, it: Item) -> list[dict]:
    """out: the outputs of model.onnx by name -> objects {"type" (card index), "mask" (text tokens), "p", "iou", "fields", "anchor"}"""
    row, off, text = it.row, it.off, it.row["text"]
    types, p = row["types"], out["object_score"]
    groups = _merge_slots(out) if len(p) > 1 else [[s] for s in range(len(p))]
    leads = [max(g, key=lambda s: p[s]) for g in groups]
    logits = np.stack([out["object_mask"][g].max(0) for g in groups]) if groups else np.zeros((0, len(off)), np.float32)
    masks = sigmoid(logits) > 0.5
    if row["no_overlap"] and len(groups) > 1:   # a token two objects claim goes to the one that is surer of it
        masks &= logits.argmax(0)[None] == np.arange(len(groups))[:, None]
    objs = []
    for s, m in zip(leads, masks):
        if not m.any():
            continue
        c = int(out["object_card"][s])
        fields = records.decode_fields(out, s, row, c) if row["fields"] else {}
        for f in row["fields"]:
            mode = records.field_expand(f, types[c])
            if f["name"] in fields and mode:
                for v in fields[f["name"]]["values"]:
                    v["value"] = expand_run(v["value"], text, off, mode)
                if fields[f["name"]]["value"] is not None:
                    fields[f["name"]]["value"] = expand_run(fields[f["name"]]["value"], text, off, mode)
        objs.append({"type": c, "mask": records.with_values(m, fields), "p": float(p[s]), "iou": float(out["object_iou"][s]), "fields": fields,
                     "anchor": int(out["object_start"][s])})
    _expand_masks(objs, it)
    objs = _group(objs, it)
    if not row["no_overlap"]:
        objs = _drop_duplicates(objs)
    whole = [o["mask"] for o in objs]
    for i, o in enumerate(objs):
        if not o["fields"]:
            o["mask"] = finish_words(o["mask"], text, off, _others(whole, i) if row["no_overlap"] and len(objs) > 1 else None)
    return records.apply(objs, row, off)


def _merge_slots(out: dict) -> list[list[int]]:
    z, m, card = out["pair"], (sigmoid(out["object_mask"]) > 0.5).astype(np.float32), out["object_card"]
    size, inter = m.sum(1), shared(m)
    score = 0.5 * (sigmoid((z + z.T) / 2) + inter / np.maximum(size[:, None] + size[None] - inter, 1))
    return _average_link(np.where(card[:, None] == card[None], score, 0), SAME_OBJECT)


def _average_link(score, thr: float) -> list[list[int]]:
    """average-link clustering: join the two closest groups until none is above thr"""
    n = len(score)
    S = score.astype(np.float64)
    np.fill_diagonal(S, -1.0)
    size, members = np.ones(n), [[i] for i in range(n)]
    while True:
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        if S[i, j] <= thr:
            return [m for m in members if m]
        new = (S[i] * size[i] + S[j] * size[j]) / (size[i] + size[j])
        new[(S[i] < 0) | (S[j] < 0)] = -1.0
        S[i, :], S[:, i] = new, new
        S[j, :], S[:, j], S[i, i] = -1.0, -1.0, -1.0
        size[i] += size[j]
        members[i] += members[j]
        members[j] = []


def _others(masks, i: int):
    out = np.zeros(len(masks[i]), dtype=bool)
    for j, m in enumerate(masks):
        if j != i:
            out |= m
    return out


def _card_expand(t: dict) -> str | None:
    e = t.get("expand")
    return None if e == "token" or t.get("granularity") == "sentence" else e


def _expand_masks(objs: list[dict], it: Item) -> None:
    text, off = it.row["text"], it.off
    before = [o["mask"] for o in objs]
    for i, o in enumerate(objs):
        mode = _card_expand(it.row["types"][o["type"]])
        if not mode:
            continue
        new = expand_mask(o["mask"], text, off, mode)
        if it.row["no_overlap"]:
            free = ~_others(before, i)
            new = (new & free) | o["mask"] if mode == "word" else new & (free | o["mask"])
        o["mask"] = new


# ------------------------------------------------------------------ the card's grouping
def _with_mask(o: dict, mask) -> dict:
    a = o["anchor"]
    return dict(o, mask=mask, fields=dict(o["fields"]), anchor=a if 0 <= a < len(mask) and mask[a] else int(np.argmax(mask)))


def _group(objs: list[dict], it: Item) -> list[dict]:
    row, off = it.row, it.off
    out = []
    for c in dict.fromkeys(o["type"] for o in objs):
        t, mine = row["types"][c], [o for o in objs if o["type"] == c]
        mode = t.get("grouping") or "instances"
        if t.get("granularity") == "sentence" and row["units"]:
            if mode == "mentions":
                out += _sentences(mine, row["units"], off)
                continue
            mine = [dict(o, mask=o["mask"] | _touched_units(o, row["units"], off)) for o in mine]
        if mode == "mentions":   # every run of tokens is an object; of two with the same run the surer one stays
            best = {}
            for o in mine:
                for a, b in token_runs(o["mask"]):
                    if (a, b) not in best or o["p"] > best[a, b]["p"]:
                        best[a, b] = o
            for (a, b), o in sorted(best.items(), key=lambda x: x[0][0]):
                m = np.zeros(len(off), dtype=bool)
                m[a:b] = True
                out.append(_with_mask(o, m))
        elif mode == "single":
            out.append(max(mine, key=lambda o: o["p"]))
        elif any(applies(f, t["name"]) for f in row["fields"]):
            out += mine
        else:
            out += _by_value(mine, row["text"], off)
    return out


def _touched_units(o: dict, units, off):
    runs = [(int(off[a, 0]), int(off[b - 1, 1])) for a, b in token_runs(o["mask"])]
    spans = []
    for a, b in runs:
        spans += [u for u in units if u[0] < b and u[1] > a] or [(a, b)]
    return span_mask(spans, off)


def _sentences(objs: list[dict], units, off) -> list[dict]:
    """one object per sentence that an object covers to at least half; objects that fill no sentence stay as they are"""
    best, rest = {}, []
    for o in objs:
        runs = [(int(off[a, 0]), int(off[b - 1, 1])) for a, b in token_runs(o["mask"])]
        hit = False
        for s, e in units:
            if e > s and 2 * sum(max(0, min(e, b) - max(s, a)) for a, b in runs) >= e - s:
                hit = True
                if (s, e) not in best or o["p"] > best[s, e]["p"]:
                    best[s, e] = o
        if not hit:
            rest.append(o)
    out = [(span_mask([u], off), o) for u, o in sorted(best.items(), key=lambda x: x[0])]
    return [_with_mask(o, m) for m, o in out if m.any()] + rest


def _by_value(objs: list[dict], text: str, off) -> list[dict]:
    """one object per distinct string (value_key), in text order"""
    groups = {}
    for o in objs:
        for a, b in token_runs(o["mask"]):
            groups.setdefault(value_key(text[int(off[a, 0]):int(off[b - 1, 1])]), []).append((o, a, b))
    out = []
    for runs in groups.values():
        m = np.zeros(len(off), dtype=bool)
        for _, a, b in runs:
            m[a:b] = True
        out.append((min(a for _, a, _ in runs), _with_mask(max(runs, key=lambda r: r[0]["p"])[0], m)))
    return [o for _, o in sorted(out, key=lambda x: x[0])]


def _drop_duplicates(objs: list[dict]) -> list[dict]:
    """Two objects of one card whose masks overlap by DUPLICATE or more, not being equal, with one's first token inside the other, become one:
    the closest two first."""
    objs = list(objs)
    while len(objs) > 1:
        M = np.stack([o["mask"] for o in objs]).astype(np.float32)
        size, inter = M.sum(1, dtype=np.float64), shared(M).astype(np.float64)
        union = size[:, None] + size[None] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
        card, anchor = np.array([o["type"] for o in objs]), np.array([o["anchor"] for o in objs])
        holds = (M[:, np.clip(anchor, 0, M.shape[1] - 1)] > 0) & ((anchor >= 0) & (anchor < M.shape[1]))[None]
        ok = (card[:, None] == card[None]) & (iou >= DUPLICATE) & (iou < 1.0) & (holds | holds.T) & ~np.eye(len(objs), dtype=bool)
        if not ok.any():
            break
        i, j = sorted(int(x) for x in np.unravel_index(int(np.argmax(np.where(ok, iou, -1.0))), iou.shape))
        hi, lo = (objs[i], objs[j]) if objs[i]["p"] >= objs[j]["p"] else (objs[j], objs[i])
        fields = dict(hi["fields"])
        for n, v in lo["fields"].items():
            if n not in fields or (not fields[n]["valid"] and v["valid"]):
                fields[n] = v
        objs[i] = dict(hi, mask=hi["mask"] | lo["mask"], anchor=min(hi["anchor"], lo["anchor"]), fields=fields)
        del objs[j]
    return objs


# ------------------------------------------------------------------ the readings of one text
def join_readings(plan, parts: list[list[dict]], length: int, same_card: bool) -> list[dict]:
    """The objects of all readings with the row's card indices. Of two from different readings that cover the same tokens (IoU of at least
    SAME_READING; with same_card only within one card) the surer one stays."""
    pool = []
    for g, (cards, objs) in enumerate(zip(plan, parts)):
        for k, o in enumerate(objs):
            pool.append((-o["p"], g, k, dict(o, type=cards[o["type"]], mask=np.pad(o["mask"], (0, length - len(o["mask"]))))))
    kept = []
    for x in sorted(pool, key=lambda x: x[:3]):
        o, g = x[3], x[1]
        if not any(g2 != g and (not same_card or o2["type"] == o["type"]) and _iou(o["mask"], o2["mask"]) >= SAME_READING for _, g2, _, o2 in kept):
            kept.append(x)
    return [x[3] for x in sorted(kept, key=lambda x: x[1:3])]


def _iou(a, b) -> float:
    both = int(np.count_nonzero(a & b))
    return both / int(np.count_nonzero(a | b)) if both else 0.0


def to_characters(objs: list[dict], it: Item) -> dict:
    """objects on tokens -> {"predicted": objects on characters, "doc_tokens", "truncated"}"""
    text, off, row = it.row["text"], it.off, it.row
    many = {f["name"] for f in row["fields"] if f.get("cardinality") == "many"}
    chars = lambda run: trim(text, int(off[run[0], 0]), int(off[run[1] - 1, 1]))
    out = []
    for o in objs:
        spans = [list(c) for s, e in char_spans(o["mask"], off) if (c := trim(text, s, e))]
        if not spans:
            continue
        fields = {}
        for n, d in o["fields"].items():
            c = chars(d["value"]) if d["value"] is not None else None
            f = {"value": {"span": list(c), "text": text[c[0]:c[1]]} if c else None, "valid": d["valid"], "p_valid": round(d["p_valid"], 3)}
            if "peak_logit" in d:
                f["peak_logit"] = round(d["peak_logit"], 6)
            if d.get("low_conf"):
                f["low_conf"] = True
            if n in many:
                f["values"] = [{"text": text[c[0]:c[1]], "span": list(c), "instances": [list(c)]} for v in d["values"] if (c := chars(v["value"]))]
            fields[n] = f
        q = {"type": row["types"][o["type"]]["name"], "spans": spans, "p": round(o["p"], 3), "iou": round(o["iou"], 3), "fields": fields}
        out.append(q | {k: o[k] for k in ("n_alt", "n_frag", "merged", "record_score", "top_share", "low_conf", "low_conf_fields") if k in o})
    return {"predicted": out, "doc_tokens": len(off), "truncated": it.truncated}


# ------------------------------------------------------------------ the windows of one long text
def join_windows(parts: list[dict], row: dict, windows, doc_tokens: int) -> dict:
    """Objects of one card that share a character in two windows become one; a card with max_records 1 gives one record for the whole text."""
    text = row["text"]
    objs = [(w, _shift(p, a)) for w, ((a, _), r) in enumerate(zip(windows, parts)) for p in r["predicted"]]
    one = {t["name"]: t.get("max_records_mode") or "merge" for t in row["types"] if t.get("max_records") == 1}
    group = list(range(len(objs)))
    for i, (wi, a) in enumerate(objs):
        for j in range(i + 1, len(objs)):
            wj, b = objs[j]
            if a["type"] != b["type"] or group[i] == group[j]:
                continue
            if a["type"] in one or (wi != wj and any(s1 < e2 and s2 < e1 for s1, e1 in a["spans"] for s2, e2 in b["spans"])):
                group = [group[i] if g == group[j] else g for g in group]
    by = collections.OrderedDict()
    for k, g in enumerate(group):
        by.setdefault(g, []).append(objs[k])
    out = []
    for members in by.values():
        first = members[0][1]
        if len(members) > 1 and first["type"] in one:
            out.append(_one_record(members, one[first["type"]], text))
            continue
        spans = []
        for _, m in members:
            spans += [list(s) for s in m["spans"] if not any(s[0] < t[1] and t[0] < s[1] for t in spans)]
        out.append(dict(first, spans=sorted(spans), p=max(m["p"] for _, m in members), fields=_join_fields([m for _, m in members], text),
                        windows=sorted({w for w, _ in members})))
    return {"predicted": out, "doc_tokens": doc_tokens, "truncated": False, "windows": [list(w) for w in windows],
            "window_truncated": sum(r["truncated"] for r in parts)}


def _shift(p: dict, by: int) -> dict:
    mv = lambda s: [s[0] + by, s[1] + by]
    fields = {}
    for n, f in p["fields"].items():
        f = fields[n] = dict(f)
        if f["value"]:
            f["value"] = dict(f["value"], span=mv(f["value"]["span"]))
        if "values" in f:
            f["values"] = [dict(v, span=mv(v["span"]), instances=[mv(i) for i in v["instances"]]) for v in f["values"]]
    return dict(p, spans=[mv(s) for s in p["spans"]], fields=fields)


def _stated(f: dict) -> bool:
    return bool(f.get("valid") and f.get("value"))


def _join_fields(members: list[dict], text: str) -> dict:
    """each field's value from the first window that states it; a list field takes the distinct values of all windows"""
    out = {}
    for n in dict.fromkeys(n for m in members for n in m["fields"]):
        have = [m["fields"][n] for m in members if n in m["fields"]]
        good = [f for f in have if _stated(f)]
        if not good:
            out[n] = dict(have[0])
            continue
        out[n] = dict(good[0], p_valid=max(f["p_valid"] for f in good))
        if any("values" in f for f in have):
            vals = {}
            for v in (v for f in have if f.get("valid") for v in f.get("values", [])):
                k = " ".join(v["text"].lower().split())
                if k in vals:
                    vals[k]["instances"] += [i for i in v["instances"] if i not in vals[k]["instances"]]
                else:
                    vals[k] = dict(v, instances=list(v["instances"]))
            out[n]["values"] = list(vals.values())
    return out


def _one_record(members, mode: str, text: str) -> dict:
    """The windows' records of a card with max_records 1 as one record. argmax: the best one. merge: every field takes its best value (one
    the model found before a filled guess, then record times value probability, then the earlier window); two fields never share text."""
    recs = [m for _, m in members]
    windows = sorted({w for w, _ in members})
    log = lambda p: math.log(max(float(p), 1e-12))
    best = max(recs, key=lambda q: q.get("record_score", log(q["p"])))
    if mode == "argmax":
        return dict(best, windows=windows)
    rank = lambda i, n: (bool(recs[i]["fields"][n].get("low_conf")), -(log(recs[i]["p"]) + log(recs[i]["fields"][n]["p_valid"])))
    names = list(dict.fromkeys(n for q in recs for n in q["fields"]))
    have = {n: [i for i, q in enumerate(recs) if n in q["fields"]] for n in names}
    good = {n: sorted((i for i in have[n] if _stated(recs[i]["fields"][n])), key=lambda i: rank(i, n)) for n in names}
    taken, fields = [], {}
    for n in sorted(names, key=lambda n: rank(good[n][0], n) if good[n] else (True, math.inf)):
        span = lambda i: recs[i]["fields"][n]["value"]["span"]
        free = [i for i in good[n] if not any(span(i)[0] < b and a < span(i)[1] for a, b in taken)]
        if not free:
            fields[n] = {k: v for k, v in dict(recs[have[n][0]]["fields"][n], valid=False, value=None).items() if k not in ("values", "low_conf")}
            continue
        f = fields[n] = _join_fields([{"fields": {n: recs[i]["fields"][n]}} for i in free], text)[n]
        taken += [tuple(v["span"]) for v in f.get("values", [])] or [tuple(f["value"]["span"])]
    spans = []
    for a, b in sorted(taken) or sorted(tuple(s) for s in best["spans"]):
        if spans and a < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    q = {k: v for k, v in best.items() if k not in ("low_conf", "low_conf_fields")}
    q.update(spans=spans, p=max(r["p"] for r in recs), fields={n: fields[n] for n in names}, merged=True, windows=windows)
    low = [n for n in names if fields[n].get("low_conf")]
    return q | ({"low_conf": True, "low_conf_fields": low} if low else {})
