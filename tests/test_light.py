"""Where the loader takes the backbone's config and tokenizer files from (no model, no network: the hub call is replaced)."""
import json

import pytest

from masklm_fast import light

CFG = {"backbone": "Qwen/Qwen3.5-0.8B", "backbone_revision": "2fc06364715b967f1860aea9cf38778875588b17"}


def package(tmp_path, with_backbone=False):
    (tmp_path / "config.json").write_text(json.dumps(CFG), encoding="utf-8")
    if with_backbone:
        (tmp_path / "backbone").mkdir()
    return str(tmp_path)


def test_explicit_folder_wins(tmp_path):
    assert light.backbone_dir(package(tmp_path, with_backbone=True), "elsewhere") == "elsewhere"


def test_package_backbone_folder(tmp_path):
    p = package(tmp_path, with_backbone=True)
    assert light.backbone_dir(p) == str(tmp_path / "backbone")


def test_pinned_download_without_weights(tmp_path, monkeypatch):
    import huggingface_hub
    seen = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: seen.update(repo=repo, **kw) or "/cache/qwen")
    assert light.backbone_dir(package(tmp_path)) == "/cache/qwen"
    assert (seen["repo"], seen["revision"]) == (CFG["backbone"], CFG["backbone_revision"])
    pats = seen["allow_patterns"]
    assert "tokenizer.json" in pats and "config.json" in pats
    assert not any(p.endswith((".safetensors", ".bin", "*", "*.json")) for p in pats)   # named files only: no weights


def test_clear_error_when_unavailable(tmp_path, monkeypatch):
    import huggingface_hub

    def fail(repo, **kw):
        raise OSError("offline")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    with pytest.raises(RuntimeError, match="backbone="):
        light.backbone_dir(package(tmp_path))
