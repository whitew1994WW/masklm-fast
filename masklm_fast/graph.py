"""Join the ONNX backbone and the exported heads (masklm_fast/heads.py) into one graph, model.onnx: token ids and cards in, scored objects out.

The backbone's nodes and weights are taken as they are (its weights stay in backbone.onnx.data); the heads' weights go to heads.onnx.data.
masklm_fast/graph_io.py describes the graph's inputs and outputs."""
from __future__ import annotations

import os

from .graph_io import INPUTS, OUTPUTS

# The slots: the best spans and sentences, at most 1024 together, at least one (a text without any gets one dummy slot that is never kept).
SEEDS = """<ir_version: 10, opset_import: ["" : 21]>
seeds (float[L, 32] span_scores, float[U] unit_best, int64[U, 2] units) => (int64[S] start, int64[S] end, int64[S] unit_ref, float[S] seed_score, bool[S] real) {
  one = Constant <value_ints: ints = [1]> ()
  minus = Constant <value_ints: ints = [-1]> ()
  cap = Constant <value_ints: ints = [1024]> ()
  c32 = Constant <value: tensor = int64 {32}> ()
  thr = Constant <value: tensor = float {-2.0}> ()
  thr_u = Constant <value: tensor = float {0.0}> ()
  flat = Reshape (span_scores, minus)
  over = Greater (flat, thr)
  over_i = Cast <to: int = 7> (over)
  n_span = ReduceSum <keepdims: int = 1> (over_i)
  over_u = Greater (unit_best, thr_u)
  over_ui = Cast <to: int = 7> (over_u)
  n_unit0 = ReduceSum <keepdims: int = 1> (over_ui)
  n_unit = Min (n_unit0, cap)
  room = Sub (cap, n_unit)
  n_s0 = Min (n_span, room)
  least = Sub (one, n_unit)
  n_s = Max (n_s0, least)
  span_v, span_i = TopK (flat, n_s)
  unit_v, unit_i = TopK (unit_best, n_unit)
  s0 = Div (span_i, c32)
  w0 = Mod (span_i, c32)
  e0 = Add (s0, w0)
  u_start = Constant <value: tensor = int64 {0}> ()
  u_end = Constant <value: tensor = int64 {1}> ()
  us_all = Gather <axis: int = 1> (units, u_start)
  ue_all = Gather <axis: int = 1> (units, u_end)
  us = Gather (us_all, unit_i)
  ue = Gather (ue_all, unit_i)
  start = Concat <axis: int = 0> (s0, us)
  end = Concat <axis: int = 0> (e0, ue)
  n_shape = Shape (span_i)
  none = Expand (minus, n_shape)
  unit_ref = Concat <axis: int = 0> (none, unit_i)
  u_shape = Shape (unit_i)
  fzero = Constant <value_floats: floats = [0.0]> ()
  u_zero = Expand (fzero, u_shape)
  seed_score = Concat <axis: int = 0> (span_v, u_zero)
  real_s = Greater (span_v, thr)
  yes = Constant <value: tensor = bool[1] {1}> ()
  real_u = Expand (yes, u_shape)
  real = Concat <axis: int = 0> (real_s, real_u)
}"""

# The slots to read: those kept, or slot 0 if there is none, because ONNX Runtime up to 1.23 divides by zero on empty matrices. TRIM drops it again.
KEEP = """<ir_version: 10, opset_import: ["" : 21]>
keep (float[S] score, bool[S] real, float threshold) => (int64[N] kept, int64[one] n_kept) {
  zero = Constant <value_ints: ints = [0]> ()
  least = Constant <value_ints: ints = [1]> ()
  over = Greater (score, threshold)
  ok = And (over, real)
  ok_i = Cast <to: int = 7> (ok)
  n_kept = ReduceSum <keepdims: int = 1> (ok_i)
  nz = NonZero (ok)
  found = Squeeze (nz, zero)
  padded = Concat <axis: int = 0> (found, zero)
  n = Max (n_kept, least)
  kept = Slice (padded, zero, n, zero)
}"""

_READ = ("object_score", "object_card", "object_start", "object_mask", "object_iou", "pair", "field_start", "field_end", "field_null")
TRIM = """<ir_version: 10, opset_import: ["" : 21]>
trim (int64[one] n_kept, float[N] all_object_score, int64[N] all_object_card, int64[N] all_object_start, float[N, L] all_object_mask, float[N] all_object_iou,
      float[N, N] all_pair, float[N, F, L] all_field_start, float[N, F, L] all_field_end, float[N, F] all_field_null)
  => (float[K] object_score, int64[K] object_card, int64[K] object_start, float[K, L] object_mask, float[K] object_iou, float[K, K] pair,
      float[K, F, L] field_start, float[K, F, L] field_end, float[K, F] field_null) {
  zero = Constant <value_ints: ints = [0]> ()
  ax1 = Constant <value_ints: ints = [1]> ()
  rows = Slice (all_pair, zero, n_kept, zero)
  pair = Slice (rows, zero, n_kept, ax1)
""" + "".join(f"  {n} = Slice (all_{n}, zero, n_kept, zero)\n" for n in _READ if n != "pair") + "}"

LENGTHS = """<ir_version: 10, opset_import: ["" : 21]>
lengths (int64[one, T] input_ids) => (int64[one] lengths) {
  lengths = Shape <start: int = 1, end: int = 2> (input_ids)
}"""


def export_parts(mods, hidden: int = 1024):
    """(Knobs, Propose, Slots, Read) -> four ONNX models with named inputs and outputs."""
    import torch
    Dim = torch.export.Dim
    D = 512
    T, L, C, N, U, S, K = 60, 40, 3, 5, 4, 7, 6
    dT, dL, dC, dF, dU, dS, dK = (Dim(n, max=m) for n, m in zip("TLCFUSK", (65536, 65536, 1024, 4096, 65536, 1025, 1025)))
    i = lambda *s: torch.zeros(*s, dtype=torch.long)
    b = lambda *s: torch.ones(*s, dtype=torch.bool)
    f = torch.randn
    ex = {"knobs": (i(T, 3), {0: dT}), "hidden": (f(1, T, hidden), {1: dT}), "sentence_ids": (i(L), {0: dL}), "doc_start": (torch.tensor(15), None),
          "card_ranges": (torch.tensor([[1, 4], [5, 7], [8, 9]]), {0: dC}), "card_is_unit": (b(C), {0: dC}), "field_pos": (i(N), {0: dF}),
          "units": (i(U, 2), {0: dU}), "tok": (f(L, D), {0: dL}), "card_vec": (f(C, D), {0: dC}), "card_ok": (b(C), {0: dC}), "field_vec": (f(N, D), {0: dF}),
          "field_ok": (b(N), {0: dF}), "offset": (f(C), {0: dC}), "unit_ids": (i(L), {0: dL}), "unit_best": (f(U), {0: dU}), "unit_card": (i(U), {0: dU}),
          "start": (i(S), {0: dS}), "end": (i(S) + 1, {0: dS}), "unit_ref": (i(S), {0: dS}), "seed_score": (f(S), {0: dS}), "kept": (torch.arange(K), {0: dK}),
          "qn": (f(S, D), {0: dS}), "seed": (f(S, D), {0: dS}), "mask": (f(S, L), {0: dS, 1: dL}), "score": (f(S), {0: dS}), "card": (i(S), {0: dS}),
          "field_attend": (b(N, N), {0: dF, 1: dF})}
    sig = [(["knobs"], ["extra"]),
           (["hidden", "sentence_ids", "doc_start", "card_ranges", "card_is_unit", "field_pos", "units"],
            ["tok", "card_vec", "card_ok", "field_vec", "field_ok", "offset", "span_scores", "unit_best", "unit_card"]),
           (["tok", "card_vec", "card_ok", "card_is_unit", "field_vec", "field_ok", "offset", "unit_ids", "unit_best", "unit_card", "start", "end", "unit_ref", "seed_score"],
            ["qn", "seed", "mask", "score", "card"]),
           (["kept", "qn", "seed", "mask", "score", "card", "start", "end", "tok", "field_vec", "field_ok", "field_attend", "sentence_ids"],
            ["all_" + n for n in _READ])]
    out = []
    for m, (ins, outs) in zip(mods, sig):
        prog = torch.onnx.export(m, tuple(ex[n][0] for n in ins), dynamo=True, dynamic_shapes=tuple(ex[n][1] for n in ins),
                                 input_names=ins, output_names=outs, opset_version=21)
        out.append(prog.model_proto)
    return out


def join(backbone, parts, head_data: str = "heads.onnx.data"):
    """backbone: ModelProto loaded without its external data; parts: export_parts(...). -> (ModelProto, bytes of the heads' weight file)."""
    import onnx
    from onnx import TensorProto, helper, parser
    knobs, propose, slots, read = parts
    seeds, keep, lengths, trim = (parser.parse_model(x) for x in (SEEDS, KEEP, LENGTHS, TRIM))
    m = onnx.ModelProto()
    m.CopyFrom(backbone)
    g = m.graph
    order = [("lengths", lengths), ("knobs", knobs), None, ("propose", propose), ("seeds", seeds), ("slots", slots), ("keep", keep), ("read", read),
             ("trim", trim)]
    nodes, blob = [], bytearray()
    for part in order:
        if part is None:
            nodes += list(g.node)
            continue
        name, p = part
        if p.functions:
            raise ValueError(f"{name}: the exporter left functions in the graph")
        shared = {v.name for v in list(p.graph.input) + list(p.graph.output)}
        ren = lambda n, name=name, shared=shared: n if (not n or n in shared) else f"{name}/{n}"
        for nd in p.graph.node:
            q = onnx.NodeProto()
            q.CopyFrom(nd)
            q.name = f"{name}/{nd.name or nd.output[0]}"
            q.input[:] = [ren(x) for x in nd.input]
            q.output[:] = [ren(x) for x in nd.output]
            for a in q.attribute:
                if a.HasField("g") or a.graphs:
                    raise ValueError(f"{name}: a node has a subgraph")
            nodes.append(q)
        for t in p.graph.initializer:
            q = onnx.TensorProto()
            q.CopyFrom(t)
            q.name = ren(t.name)
            if q.data_type == TensorProto.FLOAT and q.ByteSize() > 4096:
                raw = onnx.numpy_helper.to_array(t).tobytes()
                blob += b"\0" * (-len(blob) % 64)
                q.ClearField("raw_data"), q.ClearField("float_data")
                q.data_location = TensorProto.EXTERNAL
                for k, v in (("location", head_data), ("offset", str(len(blob))), ("length", str(len(raw)))):
                    e = q.external_data.add()
                    e.key, e.value = k, v
                blob += raw
            g.initializer.append(q)
    del g.node[:]
    g.node.extend(nodes)
    F, I, B = TensorProto.FLOAT, TensorProto.INT64, TensorProto.BOOL
    vi = helper.make_tensor_value_info
    del g.input[:], g.output[:], g.value_info[:]
    g.input.extend([vi("input_ids", I, [1, "T"]), vi("knobs", I, ["T", 3]), vi("doc_start", I, []), vi("card_ranges", I, ["C", 2]), vi("card_is_unit", B, ["C"]),
                    vi("field_pos", I, ["F"]), vi("field_attend", B, ["F", "F"]), vi("sentence_ids", I, ["L"]), vi("units", I, ["U", 2]),
                    vi("unit_ids", I, ["L"]), vi("threshold", F, [])])
    g.output.extend([vi("object_score", F, ["K"]), vi("object_card", I, ["K"]), vi("object_start", I, ["K"]), vi("object_mask", F, ["K", "L"]),
                     vi("object_iou", F, ["K"]), vi("pair", F, ["K", "K"]), vi("field_start", F, ["K", "F", "L"]), vi("field_end", F, ["K", "F", "L"]),
                     vi("field_null", F, ["K", "F"])])
    assert [v.name for v in g.input] == list(INPUTS) and [v.name for v in g.output] == list(OUTPUTS)
    g.name = "masklm"
    return m, bytes(blob)


def add_heads(folder: str, heads: dict) -> dict:
    """In a folder with backbone.onnx: write model.onnx (the whole model; the backbone's weights stay in backbone.onnx.data) and heads.onnx.data.
    heads: every tensor of the release outside the backbone, by name."""
    import onnx
    from .build import strip_debug_info
    from .heads import load_heads
    bb = onnx.load(os.path.join(folder, "backbone.onnx"), load_external_data=False)
    hidden = int({p.key: p.value for p in bb.metadata_props}.get("hidden", 1024))
    mods = load_heads(heads, hidden)
    m, blob = join(bb, export_parts(mods, hidden))
    with open(os.path.join(folder, "heads.onnx.data"), "wb") as f:
        f.write(blob)
    path = os.path.join(folder, "model.onnx")
    onnx.save(m, path)
    removed = strip_debug_info(path)
    onnx.checker.check_model(path)
    return {"nodes": len(m.graph.node), "heads_bytes": len(blob), "debug_info_removed": removed}
