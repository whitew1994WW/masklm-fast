"""MaskLM's heads (everything after the backbone) written for ONNX export: one text per call, no padding, and only what the card format can
reach. The reference is masklm's TextObjModel.forward; the weights are its tensors, under the same names.

Three modules, joined in the ONNX graph by plain nodes (masklm_fast/build.py, `join_heads`):

    Propose  scores every span of up to 32 tokens, and every sentence if a card asks for sentences
      -> top-k: the spans that become slots
    Slots    the slot decoder: each slot reads the text, the cards and the other slots; gives its keep score and card
      -> the slots above the keep threshold
    Read     token mask, pair scores and field pointers of the kept slots

Slots that are not kept still take part in the decoder (the other slots read them), so dropping them afterwards changes no answer; it only
saves the memory of their masks and field pointers."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D, HEADS, WIDTH, DK = 512, 8, 32, 128
SEED_CAP, SEED_THR, UNIT_THR, PAIR_TOPK = 1024, -2.0, 0.0, 16
N_GROUPING, BUCKETS, NEG = 3, 16, -10000.0


def seq(*dims):
    """Linear(a, b), GELU, Linear(b, c): the two-layer heads (parameter names "0" and "2" as in the reference)."""
    a, b, c = dims
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


def proj(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b))


def cumsum0(x):
    """Running sums along dim 0 in float64 with a leading zero row: sum(x[a:b]) = c[b] - c[a]."""
    return F.pad(x.double().cumsum(0), (0, 0, 1, 0))


def rope(x):
    L, dh = x.shape
    inv = torch.exp(-math.log(10000.0) * torch.arange(0, dh, 2, dtype=torch.float32) / dh)
    ang = torch.arange(L, dtype=torch.float32)[:, None] * inv[None]
    c, s = ang.cos(), ang.sin()
    a, b = x[:, 0::2], x[:, 1::2]
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


class Knobs(nn.Module):
    """knobs (T, 3) -> the control vectors (1, T, H) the backbone adds to its input embeddings. On a card's marker token: its grouping
    (0 instances, 1 mentions, 2 single), granularity (0 word, 1 span, 2 sentence) and whether the text holds one record of it (0 / 1); on
    a field's marker token only the granularity; -1 = none."""

    def __init__(self, dh):
        super().__init__()
        self.card_embed = nn.Parameter(torch.zeros(7, dh))
        self.count_embed = nn.Parameter(torch.zeros(2, dh))

    def forward(self, knobs):
        g, n, c = knobs[:, 0], knobs[:, 1], knobs[:, 2]
        pick = lambda tab, i, off=0: tab[i.clamp(min=0) + off] * (i >= 0)[:, None].float()
        return (pick(self.card_embed, g) + pick(self.card_embed, n, N_GROUPING) + pick(self.count_embed, c))[None]


class Propose(nn.Module):
    def __init__(self, dh):
        super().__init__()
        self.tok_proj, self.schema_proj = proj(dh, D), proj(dh, D)
        self.schema_kind = nn.Embedding(4, D)
        self.rb_in, self.rb_mlp = proj(dh, D), seq(3 * D + 1, D, 1)
        self.mention_qk, self.mention_bias = nn.Linear(D, 2 * 64), nn.Linear(D, 2)
        self.keep_type_q = nn.Linear(D, DK)
        self.keep_span_mean = nn.Linear(D, DK, bias=False)
        self.keep_span_first = nn.Linear(D, DK, bias=False)
        self.keep_span_last = nn.Linear(D, DK, bias=False)
        self.unit_kind_k = nn.Embedding(2, DK)
        self.unit_bias = nn.Parameter(torch.zeros(1))

    def forward(self, hidden, sentence_ids, doc_start, card_ranges, card_is_unit, field_pos, units):
        """hidden (1, T, H); sentence_ids (L,): the text's tokens are doc_start .. doc_start + L - 1; card_ranges (C, 2): token range of each
        card (empty: the card did not fit); card_is_unit (C,) bool; field_pos (F,): token of each field (-1: did not fit); units (U, 2):
        first and last text token of each sentence, (-1, -1) = none.
        -> tok (L, D), card_vec (C, D), card_ok (C,), field_vec (F, D), offset (C,), span_scores (L, 32), unit_best (U,), unit_card (U,)"""
        H = hidden[0].float()
        L = sentence_ids.shape[0]
        doc = H[doc_start + torch.arange(L)]
        tok = self.tok_proj(doc)
        # cards: the mean over the card's tokens; fields: their marker token
        pos = torch.arange(H.shape[0])[None]
        inside = ((pos >= card_ranges[:, :1]) & (pos < card_ranges[:, 1:])).float()
        n = inside.sum(1, keepdim=True)
        card_raw = (inside @ H) / n.clamp(min=1)
        card_ok = card_ranges[:, 1] > card_ranges[:, 0]
        field_ok = field_pos >= 0
        field_raw = H[field_pos.clamp(min=0)] * field_ok[:, None].float()
        card_vec = self.schema_proj(card_raw) + self.schema_kind.weight[1]
        field_vec = self.schema_proj(field_raw) + self.schema_kind.weight[2]
        # per card: the offset of its keep score for this text
        none = self.rb_in(torch.zeros_like(card_raw))   # the slot of a row instruction, which cards do not have
        mean = self.rb_in(doc.mean(0))[None].expand_as(none)
        ln = torch.log1p(torch.ones_like(card_raw[:, :1]) * L) / 8.0
        offset = self.rb_mlp(torch.cat([none, mean, self.rb_in(card_raw), ln], -1)).squeeze(-1) * card_ok.float()
        # spans of 1 .. 32 tokens inside one sentence
        q, k = self.mention_qk(tok).chunk(2, -1)
        q, k = rope(q), rope(k)
        bias = self.mention_bias(tok)
        kp, be = F.pad(k, (0, 0, 0, WIDTH)), F.pad(bias[:, 1], (0, WIDTH))
        sp = F.pad(sentence_ids, (0, WIDTH), value=-2)
        qk = torch.stack([(q * kp[o:o + L]).sum(-1) for o in range(WIDTH)], -1) / math.sqrt(q.shape[-1])
        last = torch.stack([be[o:o + L] for o in range(WIDTH)], -1)
        same = torch.stack([sp[o:o + L] == sentence_ids for o in range(WIDTH)], -1)
        span_scores = (qk + bias[:, :1] + last).masked_fill(~same, NEG)
        # whole sentences
        s, e = units[:, 0].clamp(min=0), units[:, 1].clamp(min=0)
        tq = self.keep_type_q(card_vec)
        cs = cumsum0(self.keep_span_mean(tok))
        m = ((cs[e + 1] - cs[s]) / (e - s + 1)[:, None]).float()
        u = tq @ (m + self.keep_span_first(tok[s]) + self.keep_span_last(tok[e])).T / math.sqrt(DK) + (tq @ self.unit_kind_k.weight[0])[:, None] + self.unit_bias
        u = u.masked_fill(~((card_ok & card_is_unit)[:, None] & (units[:, 0] >= 0)[None]), NEG)
        return tok, card_vec, card_ok, field_vec, field_ok, offset, span_scores, u.max(0).values, u.argmax(0)


class Attention(nn.Module):
    """The reference's MHA. The heads run one after the other: on a long text the score matrix of all heads at once would be large."""

    def __init__(self):
        super().__init__()
        self.q, self.kv, self.o = nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D)

    def forward(self, x, mem, mask=None):
        dh = D // HEADS
        q, (k, v) = self.q(x), self.kv(mem).split(D, -1)
        out = []
        for h in range(HEADS):
            a, b = h * dh, (h + 1) * dh
            w = q[:, a:b] @ k[:, a:b].T / math.sqrt(dh)
            if mask is not None:
                w = w.masked_fill(~mask, float("-inf"))
            out.append(torch.softmax(w, -1) @ v[:, a:b])
        return self.o(torch.cat(out, -1))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(D) for _ in range(4))
        self.cross_tok, self.cross_schema, self.self_attn = Attention(), Attention(), Attention()
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Identity(), nn.Linear(4 * D, D))

    def forward(self, q, tok, attend, schema, schema_ok):
        q = q + self.cross_tok(self.n1(q), tok, attend)
        q = q + self.cross_schema(self.n2(q), schema, schema_ok[None])
        h = self.n3(q)
        q = q + self.self_attn(h, h)
        return q + self.ff(self.n4(q))


class Slots(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_proj, self.seed_proj = nn.Linear(D, D), nn.Linear(3 * D, D)
        self.seed_len, self.seed_unit = nn.Embedding(WIDTH, D), nn.Embedding(2, D)
        self.seed_embed = nn.Parameter(torch.zeros(D))
        self.inst = nn.Parameter(torch.zeros(D))        # schema_proj(0) + schema_kind[0]: the empty row instruction
        self.layers = nn.ModuleList([Layer() for _ in range(3)])
        self.q_norm = nn.LayerNorm(D)
        self.type_q, self.type_k = nn.Linear(D, D), nn.Linear(D, D)
        self.mask_q, self.mask_k = seq(D, D, D), nn.Linear(D, D)
        self.mask_bias = nn.Parameter(torch.zeros(1))
        self.keep_type_q = nn.Linear(D, DK)
        self.keep_span_mean = nn.Linear(D, DK, bias=False)
        self.keep_span_first = nn.Linear(D, DK, bias=False)
        self.keep_span_last = nn.Linear(D, DK, bias=False)
        self.keep_width = nn.Embedding(WIDTH, DK)
        self.keep_bias = nn.Parameter(torch.zeros(1))

    def masks(self, qn, mk, card_k, card_ok, card_is_unit, unit_ids, n_unit_tokens):
        """Mask logits (S, L). Slots of a card that asks for sentences (all slots, if every card does) score a sentence as a whole: the mean
        over its tokens."""
        m = self.mask_q(qn) @ mk.T / math.sqrt(D) + self.mask_bias
        S, L = m.shape
        ok = (unit_ids >= 0).float()
        idx = unit_ids.clamp(min=0)
        sums = torch.zeros(S, n_unit_tokens.shape[0]).scatter_add(1, idx[None].expand(S, L), m * ok)
        pooled = (sums / n_unit_tokens.clamp(min=1))[:, idx]
        card = (self.type_q(qn) @ card_k.T / math.sqrt(D)).masked_fill(~card_ok, NEG).argmax(-1)
        use = card_is_unit[card] | card_is_unit.all()
        return torch.where(use[:, None] & (ok > 0)[None], pooled, m)

    def forward(self, tok, card_vec, card_ok, card_is_unit, field_vec, field_ok, offset, unit_ids, unit_best, unit_card, start, end, unit_ref, span_score):
        """start, end, unit_ref, span_score (S,): the slots' first and last token, their sentence (-1: a span) and span score.
        -> qn (S, D), seed (S, D), mask (S, L), score (S,) the keep probability, card (S,)"""
        L = tok.shape[0]
        is_unit = unit_ref >= 0
        ref = unit_ref.clamp(min=0)
        # the slot's start vector
        cs = cumsum0(tok)
        mean = ((cs[end + 1] - cs[start]) / (end - start + 1)[:, None]).float()
        half = D // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        ang = (start.float() / L * 100.0)[:, None] * freq
        width = (end - start).clamp(0, WIDTH - 1)
        size = torch.where(is_unit[:, None], self.seed_unit.weight[0][None], self.seed_len(width))
        seed = self.seed_proj(torch.cat([mean, tok[start], tok[end]], -1)) + size + self.pos_proj(torch.cat([ang.sin(), ang.cos()], -1)) + self.seed_embed
        # keep score: the card that likes the span best
        tq = self.keep_type_q(card_vec)
        cm = cumsum0(self.keep_span_mean(tok).float())
        sm = tq @ ((cm[end + 1] - cm[start]) / (end - start + 1)[:, None]).float().T   # no float64 MatMul: ONNX Runtime 1.22 cannot run one it has fused
        ks = (sm + tq @ self.keep_span_first(tok[start]).T + tq @ self.keep_span_last(tok[end]).T) / math.sqrt(DK) + tq @ self.keep_width(width).T
        ks = (ks + self.keep_bias + span_score).masked_fill(~card_ok[:, None], NEG)
        keep = torch.where(is_unit, unit_best[ref], ks.max(0).values)
        card = torch.where(is_unit, unit_card[ref], ks.argmax(0))
        score = torch.sigmoid(keep + offset[card])
        # decoder
        n_unit_tokens = torch.zeros_like(unit_best).scatter_add(0, unit_ids.clamp(min=0), (unit_ids >= 0).float())
        schema = torch.cat([self.inst[None], card_vec, field_vec])
        schema_ok = torch.cat([torch.ones_like(card_ok[:1]), card_ok, field_ok])
        mk, card_k = self.mask_k(tok), self.type_k(card_vec)
        q = seed
        mask = self.masks(self.q_norm(q), mk, card_k, card_ok, card_is_unit, unit_ids, n_unit_tokens)
        for layer in self.layers:
            attend = mask > 0.0
            attend = attend | ~attend.any(-1, keepdim=True)
            q = layer(q, tok, attend, schema, schema_ok)
            mask = self.masks(self.q_norm(q), mk, card_k, card_ok, card_is_unit, unit_ids, n_unit_tokens)
        return self.q_norm(q), seed, mask, score, card


class LinkHead(nn.Module):
    """Field pointers: for every kept slot and field, a score for each token as the value's first token, as its last token, and for "not
    stated"."""

    def __init__(self):
        super().__init__()
        self.inp = seq(5 * D, D, D)
        self.norm1, self.norm2, self.norm = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.in_proj, self.out_proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.linear1, self.linear2 = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
        self.q_start, self.q_end, self.k_start, self.k_end = (nn.Linear(D, D) for _ in range(4))
        self.fp_q_start, self.fp_q_end, self.fp_k_start, self.fp_k_end = (nn.Linear(D, D) for _ in range(4))
        self.null, self.bias_q = nn.Linear(D, 1), nn.Linear(D, 32)
        self.bias_tab = nn.Parameter(torch.zeros(4 * BUCKETS + 1, 32))

    def forward(self, q, seed, field_vec, field_ok, field_attend, tok, start, end, sentence_ids):
        K, N, L = q.shape[0], field_vec.shape[0], tok.shape[0]
        qe, ae, fe = q[:, None].expand(K, N, D), seed[:, None].expand(K, N, D), field_vec[None].expand(K, N, D)
        z = self.inp(torch.cat([qe, ae, fe, qe * fe, ae * fe], -1))
        # fields of the same card read each other (one pre-norm transformer layer)
        block = ~(field_attend | ~field_ok[:, None]) | (~field_ok & field_ok.any())[None]
        h, dh = self.norm1(z), D // HEADS
        qh, kh, vh = (t.reshape(K, N, HEADS, dh).transpose(1, 2) for t in self.in_proj(h).split(D, -1))
        w = (qh @ kh.transpose(-1, -2) / math.sqrt(dh)).masked_fill(block, float("-inf"))
        z = z + self.out_proj((torch.softmax(w, -1) @ vh).transpose(1, 2).reshape(K, N, D))
        z = self.norm(z + self.linear2(torch.relu(self.linear1(self.norm2(z)))))
        sc = 1.0 / math.sqrt(D)
        # distance from the slot's own span, by side and sentence
        pos = torch.arange(L)[None]
        after, before = (pos - end[:, None]).clamp(min=0), (start[:, None] - pos).clamp(min=0)
        mag = torch.floor(torch.log2((after + before).float() + 1.0) * 1.5).long().clamp(max=BUCKETS - 1)
        other = (sentence_ids[None] != sentence_ids[start][:, None]) | (sentence_ids < 0)[None]
        idx = mag + BUCKETS * (before > 0).long() + 2 * BUCKETS * other.long()
        tab = (self.bias_q(z) @ self.bias_tab.T).transpose(1, 2)                      # (K, buckets, N)
        bias = tab[torch.arange(K)[:, None], idx].transpose(1, 2)                     # (K, N, L)
        s = self.q_start(z) @ self.k_start(tok).T * sc + (self.fp_q_start(field_vec) @ self.fp_k_start(tok).T * sc)[None] + bias
        e = self.q_end(z) @ self.k_end(tok).T * sc + (self.fp_q_end(field_vec) @ self.fp_k_end(tok).T * sc)[None] + bias
        return s, e, self.null(z).squeeze(-1)


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.iou_head = seq(D + 4, D, 1)
        self.pair_bilinear = nn.Linear(D, D, bias=False)
        self.pair_fine_proj = nn.Linear(D, 128)
        self.pair_dist = nn.Embedding(16, 32)
        self.pair_fine = seq(3 * 128 + 32, 256, 1)
        self.link_head = LinkHead()

    def forward(self, kept, qn, seed, mask, score, card, start, end, tok, field_vec, field_ok, field_attend, sentence_ids):
        """kept (K,): the slots to read. -> object_score, object_card, object_start (K,), object_mask (K, L) logits, object_iou (K,),
        pair (K, K), field_start, field_end (K, F, L), field_null (K, F)"""
        S, L = mask.shape
        q, m = qn[kept], mask[kept]
        p = torch.sigmoid(m)
        cnt = p.sum(-1)
        summ = torch.stack([cnt / L, p.max(-1).values, (p > 0.5).float().sum(-1) / L, torch.log1p(cnt) / 8.0], -1)
        iou = torch.sigmoid(self.iou_head(torch.cat([q, summ], -1)).squeeze(-1))
        # pair scores: a bilinear score for all pairs, and a finer one for each slot's 16 best partners among all slots
        coarse = self.pair_bilinear(q) @ qn.T / math.sqrt(D)
        pad = PAIR_TOPK                                     # columns of padding, so that 16 candidates exist for any number of slots
        wide = F.pad(coarse, (0, pad))
        real = (torch.arange(S + pad) < S)[None] & (torch.arange(S + pad)[None] != kept[:, None])
        cand = wide.masked_fill(~real, -1e9).topk(PAIR_TOPK, -1).indices
        ok = (cand < S) & (cand != kept[:, None])
        a, st = F.pad(self.pair_fine_proj(qn), (0, 0, 0, pad)), F.pad(start, (0, pad))
        av, bv = a[kept][:, None].expand(-1, PAIR_TOPK, -1), a[cand]
        dd = (start[kept][:, None] - st[cand]).abs()
        bucket = torch.where(dd == 0, 1, 2 + torch.floor(torch.log2(dd.clamp(min=1).float())).long()).clamp(max=15)
        fine = self.pair_fine(torch.cat([av, bv, av * bv, self.pair_dist(bucket)], -1)).squeeze(-1) * ok.float()
        pair = wide.scatter_add(1, cand, fine)[:, kept]
        fs, fe, fn = self.link_head(q, seed[kept], field_vec, field_ok, field_attend, tok, start[kept], end[kept], sentence_ids)
        return score[kept], card[kept], start[kept], m, iou, pair, fs, fe, fn


def load_heads(sd: dict, dh: int = 1024):
    """The reference's head tensors (heads.safetensors, or model.safetensors without "backbone.") -> (Knobs, Propose, Slots, Read), float32."""
    sd = {k: v.float() for k, v in sd.items()}
    ren = {}
    for k, v in sd.items():
        n = k
        if n.startswith("link_head.layers.0."):
            n = "link_head." + n[len("link_head.layers.0."):]
            n = n.replace("self_attn.in_proj_", "in_proj.").replace("self_attn.out_proj", "out_proj")
        ren[n] = v
    mods = (Knobs(dh), Propose(dh), Slots(), Read())
    with torch.no_grad():
        inst = torch.nn.functional.layer_norm(sd["schema_proj.0.bias"], (D,), sd["schema_proj.1.weight"], sd["schema_proj.1.bias"], 1e-5) + sd["schema_kind.weight"][0]
    ren["inst"] = inst
    for m in mods:
        own = m.state_dict()
        miss = [k for k in own if k not in ren]
        if miss:
            raise KeyError(f"head tensors missing: {miss[:5]}")
        m.load_state_dict({k: ren[k] for k in own})
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return mods
