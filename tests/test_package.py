"""Integration tests on a compact model folder (set MASKLM_FAST_PACKAGE to it, or to a folder holding it in onnx/, as the model repository
does). With MASKLM_RELEASE set to the release (a local folder or mask-lm/MaskLM-0.8B), the outputs are also compared with the reference
package on the CPU."""
import hashlib
import json
import os

import pytest

PKG = os.environ.get("MASKLM_FAST_PACKAGE")
REL = os.environ.get("MASKLM_RELEASE")
pytestmark = pytest.mark.skipif(not PKG, reason="set MASKLM_FAST_PACKAGE to a compact model folder")
if PKG and not os.path.exists(os.path.join(PKG, "config.json")) and os.path.exists(os.path.join(PKG, "onnx", "config.json")):
    PKG = os.path.join(PKG, "onnx")

TEXT = ("Invoice 4711 from Northwind Ltd, dated 3 March 2025, total EUR 1,250.00. Contact: Ada Lovelace. "
        "The applicant, Maria Keller, was born on 4 May 1980 and lives in Graz.")


def cards():
    from masklm import Card, Field
    return [Card("person", "the name of a person", grouping="mentions"),
            Card("invoice total", "the grand total of the invoice, with currency", grouping="single"),
            Card("invoice", "an invoice", grouping="instances", fields=[Field("number", "the invoice number"),
                                                                      Field("supplier", "the company that issued the invoice"),
                                                                      Field("date", "the invoice date")])]


def plain(result):
    out = []
    for o in result.objects:
        fields = {k: (f.span[0], f.span[1]) if f.span else None for k, f in (o.fields or {}).items()}
        out.append((o.type, tuple((s.start, s.end) for s in o.spans), tuple(sorted(fields.items()))))
    return sorted(out)


@pytest.fixture(scope="module")
def fast():
    from masklm_fast import load
    return load(PKG, threads=4)


def test_files_match_config():
    cfg = json.load(open(os.path.join(PKG, "config.json"), encoding="utf-8"))
    for name, want in cfg["masklm_fast"]["files"].items():
        h = hashlib.sha256()
        with open(os.path.join(PKG, name), "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        assert h.hexdigest() == want, name


def test_extract(fast):
    r = fast.extract(TEXT, cards())
    people = {o.text.strip() for o in r.objects if o.type == "person"}
    assert {"Ada Lovelace", "Maria Keller"} <= people
    assert any(o.type == "invoice total" and "1,250.00" in o.text for o in r.objects)
    assert fast.info()["path"]["backbone_runner"] == "onnxruntime"


def test_batch_matches_single(fast):
    one = fast.extract(TEXT, cards())
    both = fast.extract_batch([TEXT, "Contact: Grace Hopper, Arlington."], cards())
    assert plain(one) == plain(both[0])


@pytest.mark.skipif(not REL, reason="set MASKLM_RELEASE to compare with the reference package")
def test_same_as_reference(fast):
    from masklm import MaskLM
    ref = MaskLM.from_pretrained(REL, device="cpu", cpu_threads=4)
    assert plain(ref.extract(TEXT, cards())) == plain(fast.extract(TEXT, cards()))
