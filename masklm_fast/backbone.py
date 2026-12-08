"""The MaskLM-0.8B backbone as one plain PyTorch module that exports to ONNX.

It computes what the reference package's backbone computes on its exact (torch) path: Qwen3.5-0.8B's text layers with the LoRA adapters
merged into the weights, made bidirectional the way MaskLM trained it:

- full-attention layers attend over the whole sequence (no causal mask; padded keys masked out);
- Gated DeltaNet layers run the gated delta rule forwards and on the reversed sequence, and the two outputs are summed before out_proj
  ("bidir_linear sum").

Input: the input embeddings (the reference package computes them: token rows plus card-control vectors) and the length of each row of a
right-padded batch. Output: the last hidden state. The cross-chunk recurrence of the delta rule is a `scan`, so the exported graph has an
ONNX Loop and accepts any sequence length. For the export, `use_fused_attention()` switches the attention to one custom op that becomes
ONNX Runtime's com.microsoft.MultiHeadAttention: on the CPU it runs tiled (no T x T score matrix in memory), and it takes no key mask, so
the exported graph is for rows without padding (one sequence per call, as masklm_fast.light runs it).

The layer code follows transformers' modeling_qwen3_5.py (5.20.2, Apache 2.0) and the reference package's qwen35.py."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 64


@dataclass
class BackboneConfig:
    hidden: int = 1024
    intermediate: int = 3584
    layer_types: list = field(default_factory=lambda: (["linear_attention"] * 3 + ["full_attention"]) * 6)
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64            # head_dim * partial_rotary_factor 0.25
    rope_theta: float = 10_000_000.0
    lin_heads: int = 16             # Gated DeltaNet: key heads = value heads
    lin_k_dim: int = 128
    lin_v_dim: int = 128
    conv_k: int = 4
    eps: float = 1e-6

    @classmethod
    def from_hf(cls, c: dict) -> "BackboneConfig":
        rp = c.get("rope_parameters") or {}
        if c.get("linear_num_key_heads") != c.get("linear_num_value_heads"):
            raise ValueError("this backbone assumes as many Gated DeltaNet key heads as value heads")
        return cls(hidden=c["hidden_size"], intermediate=c["intermediate_size"], layer_types=list(c["layer_types"]),
                   n_heads=c["num_attention_heads"], n_kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"],
                   rotary_dim=int(c["head_dim"] * rp.get("partial_rotary_factor", 1.0)), rope_theta=float(rp.get("rope_theta", 10000.0)),
                   lin_heads=c["linear_num_value_heads"], lin_k_dim=c["linear_key_head_dim"], lin_v_dim=c["linear_value_head_dim"],
                   conv_k=c["linear_conv_kernel_dim"], eps=c["rms_norm_eps"])


class RMSNorm(nn.Module):
    """Qwen3.5's zero-centred RMSNorm: x / rms(x) * (1 + w)."""

    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).to(x.dtype)


@torch.library.custom_op("masklm_fast::attention", mutates_args=())
def fused_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, scale: float) -> torch.Tensor:
    """Bidirectional attention without a mask on (B, T, num_heads * D) tensors (keys and values already repeated to num_heads): what
    com.microsoft.MultiHeadAttention computes. Exported as that op (see onnx_translations)."""
    B, T, HD = q.shape
    D = HD // num_heads

    def heads(t):
        return t.reshape(B, t.shape[1], num_heads, D).transpose(1, 2)
    o = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), scale=scale)
    return o.transpose(1, 2).reshape(B, T, HD).contiguous()


@fused_attention.register_fake
def _fused_attention_fake(q, k, v, num_heads, scale):
    return torch.empty_like(q)


def onnx_translations() -> dict:
    """custom_translation_table for torch.onnx.export: masklm_fast::attention -> com.microsoft.MultiHeadAttention (no mask, not
    unidirectional), which ONNX Runtime runs on the CPU with its tiled flash-attention kernel."""
    from onnx import defs
    from onnxscript import values
    if not defs.has("MultiHeadAttention", 1, "com.microsoft"):
        # onnx has no schemas for ONNX Runtime's contrib ops and the exporter needs one: register the part this call uses (ONNX Runtime
        # checks the node against its own, complete schema when it loads the model)
        P, A = defs.OpSchema.FormalParameter, defs.OpSchema.Attribute
        defs.register_schema(defs.OpSchema(
            "MultiHeadAttention", "com.microsoft", 1,
            inputs=[P("query", "T"), P("key", "T"), P("value", "T")], outputs=[P("output", "T")],
            type_constraints=[("T", ["tensor(float)"], "")],
            attributes=[A("num_heads", defs.OpSchema.AttrType.INT, "number of heads"),
                        A("scale", defs.OpSchema.AttrType.FLOAT, "scale of Q K^T")]))
    mha = values.Opset("com.microsoft", 1).MultiHeadAttention

    def attention(q, k, v, num_heads: int, scale: float):
        return mha(q, k, v, num_heads=num_heads, scale=scale)
    return {torch.ops.masklm_fast.attention.default: attention}


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), -1)


class Attention(nn.Module):
    def __init__(self, c: BackboneConfig):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.n_heads * c.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.n_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.n_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.n_heads * c.head_dim, c.hidden, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.eps)
        self.k_norm = RMSNorm(c.head_dim, c.eps)
        self.fused = False

    def forward(self, x, cos, sin, key_bias):
        c = self.c
        B, T, _ = x.shape
        q, gate = torch.chunk(self.q_proj(x).view(B, T, c.n_heads, c.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(B, T, c.n_heads * c.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        r = c.rotary_dim
        q = torch.cat([q[..., :r] * cos + rotate_half(q[..., :r]) * sin, q[..., r:]], -1)
        k = torch.cat([k[..., :r] * cos + rotate_half(k[..., :r]) * sin, k[..., r:]], -1)
        rep = c.n_heads // c.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        if self.fused:   # rows without padding only: no key mask
            def flat(t):
                return t.transpose(1, 2).reshape(B, T, c.n_heads * c.head_dim)
            o = fused_attention(flat(q), flat(k), flat(v), c.n_heads, c.head_dim ** -0.5)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=key_bias, scale=c.head_dim ** -0.5)
            o = o.transpose(1, 2).reshape(B, T, c.n_heads * c.head_dim)
        o = o * torch.sigmoid(gate)
        return self.o_proj(o)


def _block_masks(C: int, device=None) -> list:
    """For s = 1, 2, 4, ..., C/2: the lower-left s x s block inside each 2s x 2s diagonal block."""
    i = torch.arange(C, device=device)
    out, s = [], 1
    while s < C:
        same2 = (i[:, None] // (2 * s)) == (i[None, :] // (2 * s))
        lower = (i[:, None] // s) > (i[None, :] // s)
        out.append((same2 & lower).float())
        s *= 2
    return out


def _ut_inverse(a):
    """(I + L)^-1 for the strictly lower-triangular L = tril(a, -1) of the last two dims, which are CHUNK x CHUNK (what transformers'
    torch_chunk_gated_delta_rule gets from solve_triangular(..., unitriangular=True)), by recursive block inversion: with R the inverse of
    the block-diagonal part of size s, the inverse for size 2s is R - R @ M_off @ R, where M_off holds the lower-left s x s blocks.
    log2(CHUNK) levels of two matmuls each."""
    m = a.tril(-1)
    r = torch.eye(CHUNK, dtype=a.dtype, device=a.device).expand(a.shape)
    for mask in _block_masks(CHUNK, a.device):
        r = r - r @ (m * mask.to(a.dtype)) @ r
    return r


def _chunk_step(state, xs):
    nv, kc, q, intra, k, cd = xs
    v_new = nv - kc @ state
    out = q @ state + intra @ v_new
    state = state * cd + k.transpose(-1, -2) @ v_new
    return state, out


def gated_delta(q, k, v, g, beta, scan_fn=None):
    """Chunked gated delta rule with l2-normalised q, k (fp32). q, k: (B, T, H, Dk); v: (B, T, H, Dv); g, beta: (B, T, H). -> (B, T, H, Dv)."""
    dt = q.dtype
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q, k, v, beta, g = [x.transpose(1, 2).float() for x in (q, k, v, beta, g)]
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q * (Dk ** -0.5)
    pad = (CHUNK - T % CHUNK) % CHUNK
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    N = (T + pad) // CHUNK
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(B, H, N, CHUNK, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(B, H, N, CHUNK)
    upper = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).triu(1)
    cg = g.cumsum(-1)
    pair = (cg.unsqueeze(-1) - cg.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    dk_beta = k_beta * cg.exp().unsqueeze(-1)
    tinv = _ut_inverse(ut)
    new_values = tinv @ v_beta
    k_cumdecay = tinv @ dk_beta
    qd = q * cg.exp().unsqueeze(-1)
    kd = k * (cg[..., -1:] - cg).exp().unsqueeze(-1)
    cd = cg[..., -1].exp()[..., None, None]                # (B, H, N, 1, 1)
    xs = [x.movedim(2, 0) for x in (new_values, k_cumdecay, qd, intra, kd, cd)]
    state0 = torch.zeros(B, H, Dk, Dv, dtype=torch.float32, device=q.device)
    if scan_fn is None:
        outs, state = [], state0
        for i in range(N):
            state, o = _chunk_step(state, [x[i] for x in xs])
            outs.append(o)
        out = torch.stack(outs, 0)
    else:
        _, out = scan_fn(_chunk_step, state0, xs)
    out = out.movedim(0, 2).reshape(B, H, N * CHUNK, Dv)[:, :, :T]
    return out.transpose(1, 2).to(dt)


class GatedDeltaNet(nn.Module):
    def __init__(self, c: BackboneConfig):
        super().__init__()
        self.c = c
        self.key_dim = c.lin_heads * c.lin_k_dim
        self.value_dim = c.lin_heads * c.lin_v_dim
        conv_dim = 2 * self.key_dim + self.value_dim
        self.in_proj_qkv = nn.Linear(c.hidden, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(c.hidden, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(c.hidden, c.lin_heads, bias=False)
        self.in_proj_a = nn.Linear(c.hidden, c.lin_heads, bias=False)
        self.conv_weight = nn.Parameter(torch.zeros(conv_dim, 1, c.conv_k))
        self.dt_bias = nn.Parameter(torch.ones(c.lin_heads))
        self.A_log = nn.Parameter(torch.zeros(c.lin_heads))
        self.norm_weight = nn.Parameter(torch.ones(c.lin_v_dim))
        self.out_proj = nn.Linear(self.value_dim, c.hidden, bias=False)
        self.scan_fn = None

    def _mix(self, qkv, beta, g):
        c = self.c
        B, T, C = qkv.shape
        y = F.conv1d(qkv.transpose(1, 2), self.conv_weight.to(qkv.dtype), padding=c.conv_k - 1, groups=C)[..., :T].transpose(1, 2)
        y = F.silu(y)
        q, k, v = torch.split(y, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, T, c.lin_heads, c.lin_k_dim)
        k = k.reshape(B, T, c.lin_heads, c.lin_k_dim)
        v = v.reshape(B, T, c.lin_heads, c.lin_v_dim)
        return gated_delta(q, k, v, g, beta, self.scan_fn)

    def _gnorm(self, core, z):
        dt = core.dtype
        h = core.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.c.eps)
        h = self.norm_weight * h.to(dt)
        return (h * F.silu(z.float())).to(dt)

    def forward(self, x, valid, rev):
        c = self.c
        B, T, _ = x.shape
        x = x * valid
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, T, c.lin_heads, c.lin_v_dim)
        beta = self.in_proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)

        def flip(t):
            return t.reshape(B * T, *t.shape[2:]).index_select(0, rev).reshape(t.shape)
        fwd = self._gnorm(self._mix(qkv, beta, g), z)
        bwd = self._gnorm(flip(self._mix(flip(qkv), flip(beta), flip(g))), z)
        return self.out_proj((fwd + bwd).reshape(B, T, self.value_dim))


class MLP(nn.Module):
    def __init__(self, c: BackboneConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.down_proj = nn.Linear(c.intermediate, c.hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: BackboneConfig, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = RMSNorm(c.hidden, c.eps)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.eps)

    def forward(self, x, cos, sin, key_bias, valid, rev):
        h = self.input_layernorm(x)
        h = self.linear_attn(h, valid, rev) if self.kind == "linear_attention" else self.self_attn(h, cos, sin, key_bias)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    """forward(inputs_embeds (B, T, D), lengths (B,) int64) -> last hidden state (B, T, D). Rows are right-padded; positions past a row's
    length are padding (their outputs are not meaningful)."""

    def __init__(self, c: BackboneConfig):
        super().__init__()
        self.c = c
        self.layers = nn.ModuleList([Layer(c, k) for k in c.layer_types])
        self.norm = RMSNorm(c.hidden, c.eps)
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.rotary_dim, 2, dtype=torch.float32) / c.rotary_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def use_scan(self, on: bool = True):
        from torch._higher_order_ops.scan import scan
        for m in self.modules():
            if isinstance(m, GatedDeltaNet):
                m.scan_fn = scan if on else None
        return self

    def use_fused_attention(self, on: bool = True):
        """Attention as one op without a key mask (exported as com.microsoft.MultiHeadAttention): only for rows without padding."""
        for m in self.modules():
            if isinstance(m, Attention):
                m.fused = on
        return self

    def forward(self, inputs_embeds, lengths):
        x = inputs_embeds
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device)
        valid_b = pos[None, :] < lengths[:, None]                                   # (B, T)
        valid = valid_b.to(x.dtype)[..., None]
        L = lengths[:, None]
        rev = torch.where(valid_b, L - 1 - pos[None, :], pos[None, :].expand(B, T))
        rev = (rev + torch.arange(B, device=x.device)[:, None] * T).reshape(-1)
        key_bias = torch.zeros(B, 1, 1, T, dtype=x.dtype, device=x.device).masked_fill(~valid_b[:, None, None, :], float("-inf"))
        freqs = pos[:, None].float() * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], -1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, key_bias, valid, rev)
        return self.norm(x)


class IdsBackbone(nn.Module):
    """The exported graph: token ids -> embedding rows (the reference's table with its added-token deltas folded in) + the card-control
    vectors (`extra`, zeros where none) -> Backbone."""

    def __init__(self, c: BackboneConfig, vocab: int):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(vocab, c.hidden))
        self.backbone = Backbone(c)

    def forward(self, input_ids, extra, lengths):
        x = F.embedding(input_ids, self.table) + extra
        return self.backbone(x, lengths)


def load_merged_state(model, sd: dict) -> None:
    """Fill `model` from a merged state dict whose keys follow the Qwen3.5 text model ("layers.N.linear_attn.in_proj_qkv.weight", ...);
    the conv / norm names of the Hugging Face layout are mapped here."""
    own = model.state_dict()
    out = {}
    for k, v in sd.items():
        k2 = k[len("model."):] if k.startswith("model.") else k
        k2 = k2.replace("linear_attn.conv1d.weight", "linear_attn.conv_weight").replace("linear_attn.norm.weight", "linear_attn.norm_weight")
        if k2 in own:
            out[k2] = v
    missing = sorted(set(own) - set(out))
    if missing:
        raise KeyError(f"missing weights: {missing[:5]} ... ({len(missing)})")
    model.load_state_dict(out, strict=True)
