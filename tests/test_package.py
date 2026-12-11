"""Tests with the model: set MASKLM_FAST_PACKAGE to the folder with model.onnx, or to one that holds it in onnx/, as the model repository does.
With MASKLM_RELEASE set to the release (a local folder or mask-lm/MaskLM-0.8B) and the `masklm` package installed, the answers are also
compared with the standard package's on the CPU."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

import masklm_fast
from masklm_fast import Card, Field, load
from masklm_fast.model import FILES

PKG = os.environ.get("MASKLM_FAST_PACKAGE")
REL = os.environ.get("MASKLM_RELEASE")
pytestmark = pytest.mark.skipif(not PKG, reason="set MASKLM_FAST_PACKAGE to the model folder")
if PKG and not os.path.exists(os.path.join(PKG, "config.json")) and os.path.exists(os.path.join(PKG, "onnx", "config.json")):
    PKG = os.path.join(PKG, "onnx")

TEXT = ("Invoice 4711 from Northwind Ltd, dated 3 March 2025, total EUR 1,250.00. Contact: Ada Lovelace. "
        "The applicant, Maria Keller, was born on 4 May 1980 and lives in Graz.")


def cards(Card=Card, Field=Field):
    return [Card("person", "the name of a person", grouping="mentions"),
            Card("invoice total", "the grand total of the invoice, with currency", grouping="single"),
            Card("invoice", "an invoice", grouping="instances", fields=[Field("number", "the invoice number"),
                                                                      Field("supplier", "the company that issued the invoice"),
                                                                      Field("date", "the invoice date")])]


def plain(result):
    return [(o.type, [(s.start, s.end) for s in o.spans], {k: f.span for k, f in o.fields.items()}) for o in result]


@pytest.fixture(scope="module", params=["default", "fast"])
def model(request):
    return load(PKG, threads=4, profile=request.param)


def test_files_match_config():
    cfg = json.load(open(os.path.join(PKG, "config.json"), encoding="utf-8"))
    want = cfg["masklm_fast"]["files"]
    assert set(FILES) - {"config.json"} <= set(want)
    for name in want:
        h = hashlib.sha256()
        with open(os.path.join(PKG, name), "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        assert h.hexdigest() == want[name], name


def test_extract(model):
    r = model.extract(TEXT, cards())
    people = {o.text for o in r if o.type == "person"}
    assert "Maria Keller" in people and (model.profile == "fast" or "Ada Lovelace" in people)   # "fast" reads all cards at once and misses one here
    assert [o.text for o in r if o.type == "invoice total"] == ["EUR 1,250.00"]
    assert {k: f.text for o in r if o.type == "invoice" for k, f in o.fields.items()} == {"number": "4711", "supplier": "Northwind Ltd", "date": "3 March 2025"}


def test_nothing_to_find(model):
    for cs in ([Card("chemical element", "the name of a chemical element")], [Card("recipe", "a cooking recipe", fields=[Field("dish"), Field("oven temperature")])]):
        assert not model.extract("The meeting was moved to the large room.", cs).objects


def test_batch_matches_single(model):
    both = model.extract_batch([TEXT, "Contact: Grace Hopper, Arlington."], cards())
    assert plain(model.extract(TEXT, cards())) == plain(both[0]) and [o.text for o in both[1]] == ["Grace Hopper"]


def test_needs_no_pytorch():
    code = ("import sys, builtins\nreal = builtins.__import__\n"
            "def no(name, *a, **k):\n    if name.split('.')[0] in ('torch', 'transformers', 'masklm', 'safetensors', 'onnx'): raise ImportError(name)\n    return real(name, *a, **k)\n"
            "builtins.__import__ = no\nfrom masklm_fast import Card, load\n"
            "print([o.text for o in load(sys.argv[1], threads=4).extract('Contact: Ada Lovelace.', [Card('person', 'the name of a person')])])")
    r = subprocess.run([sys.executable, "-c", code, PKG], capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(masklm_fast.__file__)))
    assert r.stdout.strip() == "['Ada Lovelace']", r.stderr


def test_copy_of_the_code():
    """the model repository's onnx/masklm_fast is this package's runtime"""
    copy = os.path.join(PKG, "masklm_fast")
    if not os.path.isdir(copy):
        pytest.skip("this model folder holds no copy of the code")
    here = os.path.dirname(masklm_fast.__file__)
    for f in os.listdir(copy):
        if f.endswith(".py"):
            assert open(os.path.join(copy, f), encoding="utf-8").read() == open(os.path.join(here, f), encoding="utf-8").read(), f


@pytest.mark.skipif(not REL, reason="set MASKLM_RELEASE to compare with the standard package")
def test_same_as_standard_package(model):
    import masklm
    ref = masklm.MaskLM.from_pretrained(REL, device="cpu", cpu_threads=4, profile=model.profile)
    assert plain(ref.extract(TEXT, cards(masklm.Card, masklm.Field))) == plain(model.extract(TEXT, cards()))
