"""The interface of model.onnx: what goes in and what comes out. T tokens in all, L of them text, C cards, F fields, U sentences, K objects kept."""

INPUTS = {
    "input_ids": "int64 (1, T): the cards, the text, the end token",
    "knobs": "int64 (T, 3): on a card's marker token its grouping (0 instances, 1 mentions, 2 single), granularity (0 word, 1 span, 2 sentence) and 1 "
             "if it asks for one record; on a field's marker its granularity in the middle; -1 elsewhere",
    "doc_start": "int64 (): position of the first text token",
    "card_ranges": "int64 (C, 2): first token and end of each card behind its marker",
    "card_is_unit": "bool (C,): the card asks for whole sentences",
    "field_pos": "int64 (F,): query token of each field, -1 if it did not fit; F may be 0",
    "field_attend": "bool (F, F): the two fields belong to a common card",
    "sentence_ids": "int64 (L,): sentence number of each text token; no seed span crosses a sentence",
    "units": "int64 (U, 2): first and last text token of each sentence; one row of -1 if no card asks for sentences",
    "unit_ids": "int64 (L,): sentence of each text token, -1 outside",
    "threshold": "float32 (): keep objects scored above it",
}
OUTPUTS = {
    "object_score": "float32 (K,): keep probability",
    "object_card": "int64 (K,): index of its card",
    "object_start": "int64 (K,): first token of its seed span",
    "object_mask": "float32 (K, L): logit of each text token",
    "object_iou": "float32 (K,): estimated overlap of the mask with the truth",
    "pair": "float32 (K, K): logit that two of them are one object",
    "field_start": "float32 (K, F, L): logit of each text token as the first of the field's value",
    "field_end": "float32 (K, F, L): as its last",
    "field_null": "float32 (K, F): logit that the text does not state the field",
}
