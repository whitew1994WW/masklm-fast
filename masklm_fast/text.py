"""Character-level rules: sentences, whole words, and when two strings state the same value. Standard library and NumPy only."""
from __future__ import annotations

import functools
import re

import numpy as np

# ------------------------------------------------------------------ sentence units (the objects of a card with granularity "sentence")
TITLES = frozenset("mr mrs ms dr prof st jr sr inc ltd co corp vs etc al e.g i.e u.s u.k mt gen col lt sgt capt rev hon gov sen rep fig figs approx dept "
                   "univ ave blvd bros cf vol pp".split())
_END = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)")
_LINE = re.compile(r"[^\n]+")
_LAST_WORD = re.compile(r"([\w.]+)$")
_LIST_NUMBER = re.compile(r"^\s*\d{1,3}$")


def trim(text: str, a: int, b: int):
    """(a, b) without the white space at its ends, or None if nothing is left"""
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return (a, b) if b > a else None


def sentence_units(text: str) -> list[tuple[int, int]]:
    """Every line is cut after each . ! or ? (with closing quotes and brackets) that white space follows, but not after an initial, a title
    abbreviation or the number of a list item."""
    out = []
    for m in _LINE.finditer(text):
        line, base, cuts = m.group(0), m.start(), [0]
        for e in _END.finditer(line):
            if line[e.start()] == ".":
                if e.end() == e.start() + 1 and _LIST_NUMBER.match(line[:e.start()]):
                    continue
                w = _LAST_WORD.search(line[max(0, e.start() - 40):e.start()])
                if w and (w.group(1).lower().rstrip(".") in TITLES or (len(w.group(1)) == 1 and w.group(1).isalpha())):
                    continue
            cuts.append(e.end())
        cuts.append(len(line))
        out += [x for a, b in zip(cuts, cuts[1:]) if (x := trim(text, base + a, base + b))]
    return out


# ------------------------------------------------------------------ sentence breaks (no seed span crosses one; long texts are cut at them)
_ABBREV = frozenset("mr mrs ms dr prof st jr sr inc ltd co corp vs etc no nos fig figs al e.g i.e u.s u.k mt gen col lt sgt capt rev hon gov sen rep jan feb "
                    "mar apr jun jul aug sep sept oct nov dec art para sec ch vol bros pp p op cit cf approx dept est univ ave blvd rd ref eq".split())


def sentence_breaks(text: str) -> list[int]:
    out = {m.start() for m in re.finditer("\n", text)}
    for m in _END.finditer(text):
        nxt = m.end()
        while nxt < len(text) and text[nxt].isspace():
            nxt += 1
        if nxt >= len(text) or text[nxt].islower():
            continue
        if text[m.start()] == ".":
            w = _LAST_WORD.search(text, max(0, m.start() - 40), m.start())
            if w:
                word = w.group(1).lower().rstrip(".")
                if word in _ABBREV or (len(word) == 1 and word.isalpha()):
                    continue
        out.add(m.end())
    return sorted(out)


# ------------------------------------------------------------------ growing a span to whole words
_WORD_CHAR = re.compile(r"\w")
_JOIN = frozenset(".@-/:_+#&,")
_SYMBOL = frozenset(".@/:_+#&")
_MONTHS = frozenset("jan feb mar apr may jun jul aug sep sept oct nov dec".split())
_EDGE_L = frozenset(" \t\n([\"'")
_EDGE_R = frozenset(" \t\n.,;:)]\"'")


def _w(t, i):
    return 0 <= i < len(t) and _WORD_CHAR.match(t[i]) is not None


def _word(t, a, b):
    while 0 < a < len(t) and _w(t, a - 1) and _w(t, a):
        a -= 1
    while 0 < b < len(t) and _w(t, b - 1) and _w(t, b):
        b += 1
    return a, b


def _joins_number_or_code(t, s, e):
    """does t[s:e] join its two neighbours into one number, date or code (1,250.00  2025-01-05  AB-12)?"""
    i, j = s, e
    while i > 0 and _w(t, i - 1):
        i -= 1
    while j < len(t) and _w(t, j):
        j += 1
    run, left, right = t[s:e], t[i:s], t[e:j]
    if not left or not right:
        return False
    both = left.isdigit() and right.isdigit()
    if run in (".", ":", "/"):
        return both
    if run == ",":
        before = t[i - 1] if i >= 1 else " "
        return both and len(left) <= 3 and before not in ".," and len(right) == 3
    if run == "-":
        if both or (left.isdigit() and right.lower() in _MONTHS) or (left.lower() in _MONTHS and right.isdigit()):
            return True
        code = lambda x: not any(ch.islower() for ch in x)
        return code(left) and code(right) and any(ch.isdigit() for ch in left + right)
    return False


def _joins_any_symbol(t, s, e):
    return _joins_number_or_code(t, s, e) or all(ch in _SYMBOL for ch in t[s:e])


def _grow(t, a, b, joins):
    a, b = _word(t, a, b)
    while True:
        a0, b0 = a, b
        j = a
        while j > 0 and t[j - 1] in _JOIN:
            j -= 1
        if j < a and j > 0 and _w(t, j - 1) and joins(t, j, a):
            a = j - 1
            while a > 0 and _w(t, a - 1):
                a -= 1
        j = b
        while j < len(t) and t[j] in _JOIN:
            j += 1
        if j > b and j < len(t) and _w(t, j) and joins(t, b, j):
            b = j + 1
            while b < len(t) and _w(t, b):
                b += 1
        if (a, b) == (a0, b0):
            return a, b


def _round(t, a0, b0, joins):
    """each end moves to the nearer edge of the joined word it cuts"""
    a, b = a0, b0
    while a < b and t[a] in _EDGE_L:
        a += 1
    while b > a and t[b - 1] in _EDGE_R:
        b -= 1
    if a >= b:
        return a0, b0
    ta, tb = a, b
    if _w(t, a):
        s, e = _grow(t, a, a + 1, joins)
        if s < a:
            a = s if 2 * (min(b, e) - a) >= e - s else min(e, b)
    if _w(t, b - 1):
        s, e = _grow(t, b - 1, b, joins)
        if e > b:
            b = e if 2 * (b - max(a, s)) >= e - s else max(s, a)
    if a >= b:
        s, e = _grow(t, ta, tb, joins)
        return min(s, a0), max(e, b0)
    return (a0 if a == ta else a), (b0 if b == tb else b)


def expand_span(text: str, a: int, b: int, mode: str) -> tuple[int, int]:
    if mode == "word":
        return _word(text, a, b)
    a, b = _round(text, a, b, _joins_number_or_code if mode == "word_plus" else _joins_any_symbol)
    return trim(text, a, b) or (b, b)


# ------------------------------------------------------------------ the same value in other words (instances without fields)
_UNIT = {w: u for u, ws in {"tsp": "tsp teaspoon teaspoons", "tbsp": "tbsp tablespoon tablespoons", "oz": "oz ounce ounces", "lb": "lb lbs pound pounds",
                           "g": "g gram grams", "ml": "ml millilitre millilitres milliliter milliliters", "h": "h hr hrs hour hours"}.items() for w in ws.split()}
_FRACTION = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125}


@functools.lru_cache(maxsize=1 << 16)
def value_key(s: str) -> str:
    """equal for two ways of writing one value: case, punctuation, 1/2 and 0.5, tablespoons and tbsp, degrees C"""
    t = s.lower().replace("\u2044", "/").replace("\u2215", "/").replace("°", " deg ")
    t = re.sub(r"\bdeg(?:rees?)?\.?\s*c(?:elsius)?\b", " degc ", t)
    t = re.sub(r"\bdeg\s+c\b", " degc ", t)
    fr = "[" + "".join(_FRACTION) + "]"
    t = re.sub(r"(\d+)\s*(" + fr + ")", lambda m: str(int(m.group(1)) + _FRACTION[m.group(2)]), t)
    t = re.sub(fr, lambda m: str(_FRACTION[m.group(0)]), t)
    t = re.sub(r"(\d+)\s+(\d+)/(\d+)", lambda m: str(int(m.group(1)) + int(m.group(2)) / int(m.group(3))) if int(m.group(3)) else m.group(0), t)
    t = re.sub(r"(\d+)/(\d+)", lambda m: str(int(m.group(1)) / int(m.group(2))) if int(m.group(2)) else m.group(0), t)
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", t)
    k = " ".join(_UNIT.get(w, w) if w[0].isalpha() else "%g" % float(w) for w in words)
    return k or " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


# ------------------------------------------------------------------ token masks <-> characters. off: (L, 2) start and end character of each token
def token_runs(mask) -> list[tuple[int, int]]:
    """the runs [s, e) of set tokens"""
    m = np.asarray(mask, dtype=bool)
    d = np.diff(np.concatenate(([0], m.view(np.int8), [0])))
    return [(int(a), int(b)) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]


def char_spans(mask, off) -> list[list[int]]:
    """the characters a token mask covers; neighbouring tokens at most one character apart make one span"""
    spans, prev = [], None
    for i in np.nonzero(mask)[0]:
        s, e = int(off[i, 0]), int(off[i, 1])
        if spans and prev == i - 1 and s <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
        prev = i
    return spans


def span_mask(spans, off):
    """the tokens that share a character with one of the spans"""
    m = np.zeros(len(off), dtype=bool)
    for a, b in spans:
        if b > a:
            m |= (off[:, 0] < b) & (off[:, 1] > a) & (off[:, 1] > off[:, 0])
    return m


def mask_to_words(mask, text: str, off):
    """the mask grown to every word (\\w+) it touches"""
    idx = np.nonzero(mask)[0]
    words = np.array([m.span() for m in re.finditer(r"\w+", text)], dtype=np.int64).reshape(-1, 2)
    if not len(idx) or not len(words):
        return mask
    a = np.searchsorted(words[:, 1], off[idx, 0], side="right")
    b = np.searchsorted(words[:, 0], off[idx, 1], side="left")
    return mask | span_mask({(int(words[i, 0]), int(words[j - 1, 1])) for i, j in zip(a, b) if j > i}, off)


def expand_mask(mask, text: str, off, mode: str):
    """every run of the mask grown (or cut back) by expand_span"""
    if mode == "word":
        return mask_to_words(mask, text, off)
    valid = off[:, 1] > off[:, 0]
    out = mask.copy()
    for first, end in token_runs(mask):
        c = trim(text, int(off[first, 0]), int(off[end - 1, 1]))
        if not c:
            continue
        a, b = expand_span(text, *c, mode)
        if (a, b) != c:
            run = np.arange(first, end)
            out[run[valid[run] & ((off[run, 1] <= a) | (off[run, 0] >= b))]] = False
            out |= valid & (off[:, 0] < b) & (off[:, 1] > a)
    return out


def expand_run(run, text: str, off, mode: str) -> list[int]:
    """a field value's tokens [lo, hi) grown (or cut back) by expand_span"""
    lo, hi = run
    c = trim(text, int(off[lo, 0]), int(off[hi - 1, 1]))
    if not c:
        return [lo, hi]
    a, b = expand_span(text, *c, mode)
    while hi - 1 > lo and off[hi - 1, 0] >= b:
        hi -= 1
    while lo < hi - 1 and off[lo, 1] <= a:
        lo += 1
    while lo - 1 >= 0 and off[lo - 1, 1] > max(a, off[lo - 1, 0]) and off[lo - 1, 0] < off[lo, 0]:
        lo -= 1
    while hi < len(off) and off[hi, 0] < b and off[hi, 1] > max(off[hi, 0], off[hi - 1, 1]):
        hi += 1
    return [lo, hi]


def finish_words(mask, text: str, off, others=None):
    """the mask grown over letters and digits cut at either end of a run, never onto the tokens of `others`"""
    valid = off[:, 1] > off[:, 0]
    while True:
        add = np.zeros(len(mask), dtype=bool)
        for first, end in token_runs(mask):
            c = trim(text, int(off[first, 0]), int(off[end - 1, 1]))
            if not c:
                continue
            a, b = c
            while a > 0 and text[a - 1].isalnum() and text[a].isalnum():
                a -= 1
            while b < len(text) and text[b - 1].isalnum() and text[b].isalnum():
                b += 1
            if a < c[0]:
                add |= valid & (off[:, 1] > a) & (off[:, 0] < c[0])
            if b > c[1]:
                add |= valid & (off[:, 0] < b) & (off[:, 1] > c[1])
        add &= ~mask
        if others is not None:
            add &= ~others
        if not add.any():
            return mask
        mask = mask | add
