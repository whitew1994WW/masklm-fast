"""Unit tests of the plain backbone on a tiny random configuration: no model download needed.

The chunked gated delta rule is checked against the token-by-token recurrence it computes, padding must not change the outputs of the real
tokens, the fused attention op must compute the masked attention on rows without padding, and the exported ONNX graphs (the scan form of
the recurrence, an ONNX Loop; plain or fused attention) must match the PyTorch module."""
import pytest

torch = pytest.importorskip("torch", reason="the backbone's tests need the [build] extra")

from masklm_fast.backbone import CHUNK, Backbone, BackboneConfig, _ut_inverse, gated_delta

TINY = BackboneConfig(hidden=64, intermediate=128, layer_types=["linear_attention", "full_attention"], n_heads=4, n_kv_heads=2,
                      head_dim=32, rotary_dim=8, lin_heads=2, lin_k_dim=16, lin_v_dim=16)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    m = Backbone(TINY).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def recurrent_delta(q, k, v, g, beta):
    """The gated delta rule one token at a time (l2-normalised q, k; q scaled by Dk^-0.5): S = S * exp(g); v' = beta * (v - k S);
    S = S + k^T v'; o = q S."""
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q = q.float() * torch.rsqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6) * Dk ** -0.5
    k = k.float() * torch.rsqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    S = torch.zeros(B, H, Dk, Dv)
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kt, vt = k[:, t], v[:, t].float()
        vn = beta[:, t, :, None] * (vt - torch.einsum("bhk,bhkv->bhv", kt, S))
        S = S + torch.einsum("bhk,bhv->bhkv", kt, vn)
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1)


def test_ut_inverse():
    torch.manual_seed(1)
    a = torch.randn(3, CHUNK, CHUNK) * 0.3
    r = _ut_inverse(a)
    eye = torch.eye(CHUNK)
    assert torch.allclose((eye + a.tril(-1)) @ r, eye.expand_as(r), atol=1e-4)


@pytest.mark.parametrize("T", [1, 37, CHUNK, 150])
def test_chunked_matches_recurrence(T):
    torch.manual_seed(2)
    B, H, Dk, Dv = 2, 2, 8, 8
    q, k, v = torch.randn(B, T, H, Dk), torch.randn(B, T, H, Dk), torch.randn(B, T, H, Dv)
    g = -torch.rand(B, T, H) * 0.5
    beta = torch.rand(B, T, H)
    want = recurrent_delta(q, k, v, g, beta)
    got = gated_delta(q, k, v, g, beta)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


def test_padding_does_not_change_real_tokens():
    m = tiny_model()
    x = torch.randn(1, 90, TINY.hidden)
    with torch.no_grad():
        alone = m(x, torch.tensor([90]))
        padded = m(torch.cat([x, torch.randn(1, 40, TINY.hidden)], 1), torch.tensor([90]))
        batch = m(torch.cat([torch.cat([x, torch.zeros(1, 40, TINY.hidden)], 1), torch.randn(1, 130, TINY.hidden)]), torch.tensor([90, 130]))
    assert torch.allclose(alone, padded[:, :90], atol=1e-5)
    assert torch.allclose(alone[0], batch[0, :90], atol=1e-5)


def test_fused_attention_matches_masked_attention():
    m = tiny_model()
    x = torch.randn(2, 70, TINY.hidden)
    lengths = torch.tensor([70, 70])
    with torch.no_grad():
        want = m(x, lengths)
        got = m.use_fused_attention(True)(x, lengths)
    assert torch.allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("fused", [False, True])
def test_onnx_export_matches_torch(tmp_path, fused):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    import numpy as np
    import onnx
    import onnxruntime as ort
    from masklm_fast.backbone import onnx_translations
    m = tiny_model().use_scan(True).use_fused_attention(fused)
    x, lengths = torch.randn(2, 150, TINY.hidden), torch.tensor([150, 150 if fused else 97])
    b, t = torch.export.Dim("batch", max=64), torch.export.Dim("seq", max=32768)
    prog = torch.onnx.export(m, (x, lengths), dynamo=True, dynamic_shapes=({0: b, 1: t}, {0: b}), input_names=["inputs_embeds", "lengths"],
                             output_names=["hidden"], opset_version=21, custom_translation_table=onnx_translations() if fused else None)
    path = str(tmp_path / "tiny.onnx")
    prog.save(path)
    from masklm_fast.build import strip_debug_info
    assert strip_debug_info(path) > 0      # the exporter's stack traces and module names; the checks below run on the stripped graph

    def nodes(g):
        for nd in g.node:
            yield nd
            for at in nd.attribute:
                for sg in ([at.g] if at.HasField("g") else []) + list(at.graphs):
                    yield from nodes(sg)
    model = onnx.load(path)
    assert not any(nd.metadata_props or nd.doc_string for nd in nodes(model.graph))
    ops = {n.op_type for n in model.graph.node}
    assert ("MultiHeadAttention" in ops) == fused
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    cases = (((2, 150), [150, 150]), ((1, 33), [33]), ((1, 257), [257])) if fused else         (((2, 150), [150, 97]), ((1, 33), [33]), ((3, 257), [257, 1, 200]))
    for shape, lens in cases:
        x2, l2 = torch.randn(*shape, TINY.hidden), torch.tensor(lens)
        with torch.no_grad():
            want = m(x2, l2).numpy()
        got = s.run(None, {"inputs_embeds": x2.numpy(), "lengths": l2.numpy()})[0]
        valid = (torch.arange(shape[1])[None] < l2[:, None]).numpy()
        assert np.abs(got - want)[valid].max() < 1e-4
