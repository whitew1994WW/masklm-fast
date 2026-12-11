"""The runtime without the model: a small tokenizer and a stand-in for model.onnx that marks given words. No download, no PyTorch."""
import os
import re
import threading

import numpy as np
import pytest

from masklm_fast import Card, CardError, Field, rules
from masklm_fast.cards import build_row
from masklm_fast.graph_io import INPUTS, OUTPUTS
from masklm_fast.model import PROFILES, MaskLM
from masklm_fast.sequence import MARKS, Encoder

TEXT = "Invoice 4711 from Northwind Ltd, dated 3 March 2025, total EUR 1,250.00. Contact: Ada Lovelace. Ada Lovelace paid late."


@pytest.fixture(scope="module")
def tokenizer_file(tmp_path_factory):
    """one token per character, plus the model's marks"""
    from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers
    t = Tokenizer(models.WordLevel({"[UNK]": 0, **{chr(c): c - 31 for c in range(32, 127)}}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    t.add_special_tokens([AddedToken(m, special=True) for m in MARKS.values()])
    p = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    t.save(str(p))
    return str(p)


def fake_model(tokenizer_file, finds, profile="default", max_len=16384, max_prefix=1024):
    """a MaskLM whose network marks what `finds` says: {card name: [(pattern, score, {field name: pattern})]}"""
    m = MaskLM.__new__(MaskLM)
    m.profile, m._lock, m.encoder = profile, threading.Lock(), Encoder(tokenizer_file, max_len, max_prefix)
    m.calls = []

    def run(item, threshold):
        feeds = m.encoder.feeds(item)
        assert set(feeds) | {"threshold"} == set(INPUTS)
        m.calls.append([t["name"] for t in item.row["types"]])
        text, off, (L, F) = item.row["text"], item.off, (len(item.off), len(item.row["fields"]))
        inside = lambda a, b: (off[:, 0] >= a) & (off[:, 1] <= b)
        found = []
        for c, t in enumerate(item.row["types"]):
            for pattern, score, fields in finds.get(t["name"], []):
                for hit in re.finditer(pattern, text):
                    if score > threshold and inside(*hit.span()).any():
                        found.append((c, hit, score, fields))
        K = len(found)
        out = {"object_score": np.array([f[2] for f in found], np.float32), "object_card": np.array([f[0] for f in found], np.int64),
               "object_start": np.zeros(K, np.int64), "object_mask": np.full((K, L), -200, np.float32), "object_iou": np.full(K, .9, np.float32),
               "pair": np.full((K, K), -9, np.float32), "field_start": np.full((K, F, L), -20, np.float32), "field_end": np.full((K, F, L), -20, np.float32),
               "field_null": np.full((K, F), 9, np.float32)}
        for k, (c, hit, _, fields) in enumerate(found):
            on = np.nonzero(inside(*hit.span()))[0]
            out["object_start"][k], out["object_mask"][k, on] = on[0], 9
            for j, f in enumerate(item.row["fields"]):
                v = re.compile(fields[f["name"]]).search(text, hit.start()) if f["name"] in fields else None
                if v:
                    on = np.nonzero(inside(*v.span()))[0]
                    out["field_start"][k, j, on[0]], out["field_end"][k, j, on[-1]], out["field_null"][k, j] = 9, 9, -20
        assert set(out) == set(OUTPUTS)
        return out
    m.run = run
    return m


def found(result):
    return [(o.type, [s.text for s in o.spans]) for o in result]


def test_spans_are_slices_in_text_order(tokenizer_file):
    r = fake_model(tokenizer_file, {"person": [("Ada Lovelace", .9, {})], "total": [("EUR 1,250.00", .8, {})]}).extract(TEXT, [Card("person"), Card("total")])
    assert found(r) == [("total", ["EUR 1,250.00"]), ("person", ["Ada Lovelace"]), ("person", ["Ada Lovelace"])]
    assert all(TEXT[s.start:s.end] == s.text for o in r for s in o.spans) and not r.truncated


def test_words_are_completed(tokenizer_file):
    assert found(fake_model(tokenizer_file, {"person": [("da Love", .9, {})]}).extract(TEXT, [Card("person")])) == [("person", ["Ada Lovelace"])] * 2


def test_threshold_and_min_confidence(tokenizer_file):
    m = fake_model(tokenizer_file, {"person": [("Ada Lovelace", .3, {}), ("Northwind", .9, {})]})
    n = lambda **kw: len(m.extract(TEXT, [Card("person")], **kw).objects)
    assert (n(), n(threshold=.2), n(threshold=.2, min_confidence=.5)) == (1, 3, 1)


def test_records(tokenizer_file):
    card = Card("invoice", grouping="instances", fields=[Field("number"), Field("supplier"), Field("due date")])
    r = fake_model(tokenizer_file, {"invoice": [("4711", .9, {"number": "4711", "supplier": "Northwind Ltd"})]}).extract(TEXT, [card])
    assert found(r) == [("invoice", ["4711", "Northwind Ltd"])]
    f = r.objects[0].fields
    assert {k: v.text for k, v in f.items()} == {"number": "4711", "supplier": "Northwind Ltd", "due date": None} and not f["due date"].valid


def test_objects_of_different_cards_share_no_words(tokenizer_file):
    m = fake_model(tokenizer_file, {"person": [("Ada Lovelace", .9, {})], "name": [("Ada", .7, {})]})
    assert {t for t, _ in found(m.extract(TEXT, [Card("person"), Card("name")]))} == {"person"}
    assert {t for t, _ in found(m.extract(TEXT, [Card("person"), Card("name")], allow_overlap=True))} == {"person", "name"}


@pytest.mark.parametrize("profile,calls", [("default", 3), ("fast", 1)])
def test_profiles_read_cards_apart_or_together(tokenizer_file, profile, calls):
    m = fake_model(tokenizer_file, {}, profile)
    assert set(PROFILES) == {"default", "fast"}
    m.extract(TEXT, [Card("person"), Card("total"), Card("date")])
    assert len(m.calls) == calls and sorted(n for c in m.calls for n in c) == ["date", "person", "total"]


@pytest.mark.parametrize("profile", ["default", "fast"])
def test_long_text_is_read_in_windows(tokenizer_file, profile):
    text = "\n\n".join(f"Paragraph {i}. " + ("Ada Lovelace spoke. " if i % 10 == 3 else "Nothing to see here. ") * 3 for i in range(60))
    m = fake_model(tokenizer_file, {"person": [("Ada Lovelace", .9, {})]}, profile, max_len=700)
    r = m.extract(text, [Card("person")])
    assert len(m.calls) > 3 and not r.truncated
    assert [s.start for o in r for s in o.spans] == [x.start() for x in re.finditer("Ada Lovelace", text)]


def test_empty_text_and_wrong_types(tokenizer_file):
    m = fake_model(tokenizer_file, {})
    assert m.extract(" \n", [Card("person")]).warnings == ["empty text"]
    with pytest.raises(TypeError):
        m.extract_batch("a string", [Card("person")])
    with pytest.raises(ValueError):
        m.extract(TEXT, [Card("person")], postprocess=["no such rule"])


@pytest.mark.parametrize("cards", [[], [Card("")], [Card("a"), Card("a")], [Card("a", grouping="some")], [Card("a", max_count=0)], [Card("a", fields=[Field("")])],
                                   [Card("a", fields=[Field("x"), Field("x")])], [Card("a", fields=[Field("x", cardinality="many")])]])
def test_bad_cards(cards):
    with pytest.raises(CardError):
        build_row(TEXT, cards)


def test_list_items():
    cut = lambda s: [s[a:b] for a, b in rules.list_items(s, 0, len(s))]
    assert cut("red, green and blue") == ["red", "green", "blue"]
    assert cut("Smith and Sons") == ["Smith and Sons"]
    assert cut("Lovelace, Ada") == ["Lovelace, Ada"]
    assert cut("A-1 and B-2") == ["A-1", "B-2"]


def record(values, p, text, score=5.0):
    f = lambda v: {"value": {"span": v, "text": text[v[0]:v[1]]}, "valid": True, "p_valid": .9, "peak_logit": score}
    return {"type": "r", "p": p, "spans": list(values.values()), "fields": {k: f(v) for k, v in values.items()}}


def test_rules_on_records():
    text = "Ada paid 10 EUR. Ada paid 10 EUR."
    row = build_row(text, [Card("r", grouping="instances", fields=[Field("who"), Field("amount")])])
    one, two = record({"who": [0, 3], "amount": [9, 15]}, .9, text), record({"who": [17, 20], "amount": [26, 32]}, .8, text)
    assert len(rules.apply(row, {"predicted": [one, two]})["predicted"]) == 1                          # the same values twice: dedupe
    assert len(rules.apply(row, {"predicted": [one, two]}, rules.chosen_rules(["no_reuse"]))["predicted"]) == 2
    weak = record({"who": [17, 20], "amount": [26, 32]}, .8, text, score=-5.0)
    assert len(rules.apply(row, {"predicted": [one, weak]}, rules.chosen_rules(["field_cut"]))["predicted"]) == 1
    assert rules.chosen_rules(True) == rules.RULES and rules.chosen_rules(False) == ()


def test_shared_tokens_without_blas():
    from masklm_fast import decode
    m = (np.random.default_rng(0).random((40, 700)) < 0.3).astype(np.float32)
    got = decode.shared(m)
    assert got.dtype == np.float32 and got.tolist() == [[float(((a > 0) & (b > 0)).sum()) for b in m] for a in m]
    assert decode.shared(m[:0]).shape == (0, 0)
    for f in ("decode.py", "records.py"):   # see decode.shared
        with open(os.path.join(os.path.dirname(decode.__file__), f), encoding="utf-8") as s:
            assert not re.search(r"^(?!.*The same as).* @ ", s.read(), re.M), f
