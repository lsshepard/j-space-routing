"""Baseline and causal evaluation for P3 practice checkpoints."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

import torch

from jsr.interventions import concept_directions, edit_layer, matched_edit, swap_delta
from jsr.models import Handles, capture, encode_items, load_lens, load_model, render_prompt
from jsr.p3_data import TEST_TEMPLATE, arithmetic_item, foil_assignments, make_design
from jsr.projected_refit import ProjectedLens

MODEL = "llama3.1-8b-it"
LAYERS = tuple(range(5, 15))
MIN_ACCURACY = 0.85
MIN_NET_SWAP = 1.0


def _token(tok, text):
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) != 1 or not tok.decode(ids).strip():
        raise ValueError(f"Expected one non-whitespace token for {text!r}: {ids}")
    return ids[0]


def _encode(tok, spec, item, answer, foil):
    prompt = render_prompt(tok, spec, item)
    encoded = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
    start, stop = item.meta["cue"]
    cue = [i for i, (lo, hi) in enumerate(encoded.offset_mapping) if lo < stop and hi > start]
    if not cue:
        raise ValueError(f"Cannot locate cue in {prompt!r}")
    ids = encoded.input_ids
    for output in (answer, foil):
        full = tok(prompt + str(output), add_special_tokens=True).input_ids
        if full != ids + [_token(tok, str(output))]:
            raise ValueError(f"Unexpected answer token boundary for {prompt + str(output)!r}")
    return ids, cue


def _pack(batch, pad, device, *, left=False):
    width = max(len(row) for row in batch)
    ids = torch.full((len(batch), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(batch):
        loc = slice(width - len(row), width) if left else slice(0, len(row))
        ids[i, loc] = torch.tensor(row)
        mask[i, loc] = 1
    return ids.to(device), mask.to(device)


def score_set(model, tok, spec, lens, problems, *, template=TEST_TEMPLATE, seed=0, **kwargs):
    items = [arithmetic_item(p, template) for p in problems]
    return score_items(model, tok, spec, lens, items, foil_assignments(problems, seed), seed=seed, **kwargs)


def decode_answer(completion, numeric):
    if numeric:
        found = re.match(r"\s*(\d+)(?=\s|[!?]|\.(?!\d)|$)", completion)
        return int(found[1]) if found else None
    first_line = completion.lstrip().split("\n", 1)[0]
    return re.split(r"[.!?]", first_line, maxsplit=1)[0].strip()


@torch.inference_mode()
def score_items(model, tok, spec, lens, items, assignment, *, layers=LAYERS, seed=0,
                batch_size=12, position="cue", fixed_norms=None, readout=False):
    """Score clean and edited answer logits with the same encodings used by training."""
    model.eval()
    spec = replace(spec, chat=False)
    handles = Handles(model)
    device = next(model.parameters()).device
    numeric = items[0].family == "p3_arithmetic"
    cast_answer = int if numeric else lambda a: a.strip()
    rows, encoded = [], []
    training_encoding = encode_items(tok, spec, items)
    for index, item in enumerate(items):
        partners = [items[j] for j in assignment[index]]
        input_ids, cue = _encode(tok, spec, item, item.answer, partners[0].answer)
        _encode(tok, spec, item, item.answer, partners[1].answer)
        plen = training_encoding.prompt_len[index].item()
        expected = training_encoding.input_ids[index, :plen + 1].tolist()
        if input_ids + [_token(tok, item.answer)] != expected or plen != len(input_ids):
            raise ValueError(f"Training/pilot encoding diverged for {item.entity}/{item.rule}")
        if position == "final":
            cue = [len(input_ids) - 1]
        elif position == "cue_end":
            cue = cue[-1:]
        elif position != "cue":
            raise ValueError(f"Unknown intervention position: {position}")
        encoded.append((input_ids, cue))

        def describe(it):
            return {"entity": it.entity, "intermediate": it.intermediate.strip(),
                    "intermediate_token_id": _token(tok, it.intermediate),
                    "answer": cast_answer(it.answer), "answer_token_id": _token(tok, it.answer)}

        row = {**describe(item), "operation": item.rule, "template": item.template,
               "prompt": item.prefix, "cue_positions": cue,
               "partners": [{**describe(other), "layers": {}} for other in partners]}
        if numeric:
            row.update(sum=int(item.intermediate), multiplier=item.meta["problem"]["multiplier"])
        rows.append(row)

    # Batch generation uses left padding; the intervention passes use right padding.
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        ids, mask = _pack([e[0] for e in encoded[start:stop]], tok.pad_token_id, device, left=True)
        generation = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                    max_new_tokens=6, pad_token_id=tok.pad_token_id)
        for row, completion in zip(rows[start:stop], tok.batch_decode(generation[:, ids.shape[1]:],
                                                                      skip_special_tokens=True)):
            row["completion"] = completion
            row["prediction"] = decode_answer(completion, numeric)
            row["correct"] = row["prediction"] == row["answer"]

    fields = ("intermediate_token_id", "answer_token_id")
    token_ids = sorted({row[f] for row in rows for f in fields})
    indexes = {token: i for i, token in enumerate(token_ids)}
    projected = isinstance(lens, ProjectedLens)
    if projected and readout:
        bank_index = {token: i for i, token in enumerate(lens.token_ids)}
    for layer in layers:
        vectors = concept_directions(handles, lens, layer, token_ids)
        if projected and readout:
            bank = lens.directions(layer, lens.token_ids, device)
        random = torch.Generator().manual_seed(seed + 1717 + layer)
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            chunk = rows[start:stop]
            ids, mask = _pack([e[0] for e in encoded[start:stop]], tok.pad_token_id, device)
            batch_rows = torch.arange(len(chunk), device=device)
            last = mask.sum(dim=1) - 1
            cue_lengths = [len(e[1]) for e in encoded[start:stop]]
            width = max(cue_lengths)
            # Pad with BOS positions. Their activation is always preserved by the edit mask.
            cue = torch.tensor([e[1] + [0] * (width - len(e[1])) for e in encoded[start:stop]], device=device)
            cue_mask = torch.arange(width, device=device)[None] < torch.tensor(cue_lengths, device=device)[:, None]

            def forward():
                return model(input_ids=ids, attention_mask=mask,
                             use_cache=False).logits[batch_rows, last].float()

            if readout:
                with capture(handles, [layer]) as captured:
                    clean = forward()
                resid = captured[layer][batch_rows[:, None], cue].float()
                sum_ids = [row["intermediate_token_id"] for row in chunk]
                if projected:
                    lens_logits = resid @ bank.T
                    sum_ids = [bank_index[token] for token in sum_ids]
                else:
                    lens_logits = handles.unembed(lens.transport(resid, layer)).float()
                sum_ids = torch.tensor(sum_ids, device=device)
                target = lens_logits.gather(-1, sum_ids[:, None, None].expand(-1, cue.shape[1], 1))
                ranks = (lens_logits > target).sum(-1) + 1
                for row, values in zip(chunk, ranks.cpu().tolist()):
                    key = "bank_readout_rank" if projected else "readout_rank"
                    row.setdefault(key, {})[layer] = values[:len(row["cue_positions"])]
            else:
                clean = forward()
            gold_id = [row["answer_token_id"] for row in chunk]
            for k in range(2):
                pairs = [row["partners"][k] for row in chunk]
                foil_id = [pair["answer_token_id"] for pair in pairs]
                concept = vectors[torch.tensor([(indexes[r["intermediate_token_id"]], indexes[p["intermediate_token_id"]])
                                                for r, p in zip(chunk, pairs)], device=device)]
                answers = vectors[torch.tensor([(indexes[r["answer_token_id"]], indexes[p["answer_token_id"]])
                                                for r, p in zip(chunk, pairs)], device=device)]
                norm = {}

                def intervention(h, kind):
                    x = h[batch_rows[:, None], cue]
                    if kind == "random":
                        gaussian = torch.randn(x.shape, generator=random).to(device)
                        y = matched_edit(x, norm["concept_delta"], gaussian)
                    else:
                        delta = swap_delta(x, concept if kind == "concept" else answers)
                        if fixed_norms is not None and kind == "concept":
                            ref = fixed_norms[layer, k][start:stop]
                            target = torch.tensor([v + [0.] * (width - len(v)) for v in ref], device=device)
                            delta = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12) * target[..., None]
                        y = (x.float() + delta).to(x.dtype)
                    y = torch.where(cue_mask[..., None], y, x)
                    realized = y.float() - x.float()
                    norm[kind] = [vals[:n] for vals, n in zip(realized.norm(dim=-1).cpu().tolist(), cue_lengths)]
                    if kind == "concept":
                        norm["concept_delta"] = realized
                    result = h.clone()
                    result[batch_rows[:, None], cue] = y
                    return result

                def scores(logits):
                    lp = logits.log_softmax(-1)
                    return torch.stack((logits[batch_rows, gold_id], logits[batch_rows, foil_id],
                                        lp[batch_rows, gold_id], lp[batch_rows, foil_id]), dim=-1).cpu().tolist()

                metrics = {"clean": scores(clean)}
                for kind in ("concept", "random", "answer"):
                    with edit_layer(handles, layer, lambda h, kind=kind: intervention(h, kind)):
                        metrics[kind] = scores(forward())
                if layer == layers[0]:
                    for row, margin in zip(chunk, (clean[batch_rows, gold_id] - clean[batch_rows, foil_id]).tolist()):
                        row.setdefault("clean_margin", []).append(margin)
                for i, pair in enumerate(pairs):
                    pair["layers"][layer] = {"scores": {key: val[i] for key, val in metrics.items()},
                                             "norm": {key: norm[key][i] for key in metrics if key != "clean"}}
        print(f"Scored layer {layer} at {position} on {len(rows)} prompts", flush=True)
    return rows


def shift(layer, condition):
    clean, edited = layer["scores"]["clean"], layer["scores"][condition]
    return (edited[1] - edited[0]) - (clean[1] - clean[0])


def item_effect(row, kind):
    return mean(shift(layer, kind) for partner in row["partners"] for layer in partner["layers"].values())


def summarize(rows):
    by_entity = defaultdict(list)
    for row in rows:
        by_entity[row["entity"]].append(item_effect(row, "concept") - item_effect(row, "random"))
    blocks = [mean(v) for v in by_entity.values()]
    rng = Random(832)
    bootstrap = sorted(mean(rng.choices(blocks, k=len(blocks))) for _ in range(2000))
    effects = {k: mean(item_effect(row, k) for row in rows) for k in ("concept", "random", "answer")}
    block_key = "operand_pairs" if "sum" in rows[0] else "countries"
    result = {"items": len(rows), block_key: len(blocks), "accuracy": mean(r["correct"] for r in rows),
            "effects": effects, "net_swap": mean(blocks), "net_swap_ci95": [bootstrap[50], bootstrap[1949]],
            "per_layer": {int(l): {k: mean(shift(p["layers"][l], k) for r in rows for p in r["partners"])
                                   for k in effects} for l in rows[0]["partners"][0]["layers"]}}
    for key, summary_key in (("readout_rank", "readout_hit_at_10"),
                             ("bank_readout_rank", "bank_readout_hit_at_10")):
        if key in rows[0]:
            bands = [[min(v) for v in r[key].values()] for r in rows]
            result[summary_key] = mean(min(x) <= 10 for x in bands)
    return result


def run_pilot(device=None):
    model, tok, spec = load_model(MODEL, device=device)
    lens = load_lens(MODEL, "jlens")
    design = make_design(381)
    rows = score_set(model, tok, spec, lens, design.evaluation["development"], seed=381)
    summary = summarize(rows)
    summary["gate"] = bool(summary["accuracy"] >= MIN_ACCURACY and summary["net_swap"] >= MIN_NET_SWAP
                           and summary["net_swap_ci95"][0] > 0)
    return {"model": spec.hf_id, "model_revision": spec.model_revision or getattr(model.config, "_commit_hash", None),
            "model_dtype": str(next(model.parameters()).dtype), "torch": str(torch.__version__),
            "lens": spec.lenses["jlens"], "lens_revision": spec.lens_revision, "design_seed": 381, "template": TEST_TEMPLATE,
            "layers": LAYERS, "gate_thresholds": {"accuracy": MIN_ACCURACY, "net_swap": MIN_NET_SWAP},
            "score_fields": ["gold_logit", "foil_logit", "gold_logprob", "foil_logprob"],
            "summary": summary, "records": rows}



def score_geography(model, tok, spec, lens, problems, *, template=2, seed=381, **kwargs):
    from jsr.p3_geo import geography_foils, geography_item

    items = [geography_item(p, template) for p in problems]
    return score_items(model, tok, spec, lens, items, geography_foils(problems, seed), seed=seed, **kwargs)


def run_geography_pilot(device=None, *, include_last=False):
    from jsr.p3_geo import RULES, SCREEN_RULES, TEST_TEMPLATE, TRAIN_TEMPLATES, make_geography_design

    model, tok, spec = load_model(MODEL, device=device)
    lens = load_lens(MODEL, "jlens")
    seed = 381
    design = make_geography_design(tok, seed, include_last=include_last)
    rules = SCREEN_RULES if include_last else RULES
    development = design.evaluation["development"]
    cases = {t: score_geography(model, tok, spec, lens, development, template=t, seed=seed, readout=True)
             for t in (*TRAIN_TEMPLATES, TEST_TEMPLATE)}
    # Check each rule in the actual training formats, then again in the reserved evaluation format.
    groups = {"training_wordings": cases[0] + cases[1], "heldout_wording": cases[2]}
    summary = {}
    for name, records in groups.items():
        checks = {rule: summarize([r for r in records if r["operation"] == rule]) for rule in rules}
        for check in checks.values():
            check["gate"] = (check["accuracy"] >= MIN_ACCURACY and check["net_swap"] >= MIN_NET_SWAP
                             and check["net_swap_ci95"][0] > 0)
        summary[name] = {"pooled": summarize(records), "by_operation": checks,
                         "gate": all(c["gate"] for c in checks.values())}
    summary["gate"] = all(summary[k]["gate"] for k in groups)
    return {"model": spec.hf_id, "model_revision": spec.model_revision, "lens": spec.lenses["jlens"],
            "lens_revision": spec.lens_revision, "model_dtype": str(next(model.parameters()).dtype),
            "torch": str(torch.__version__), "design_seed": seed, "layers": LAYERS,
            "gate_thresholds": {"accuracy": MIN_ACCURACY, "net_swap": MIN_NET_SWAP, "ci_lower_gt": 0},
            "score_fields": ["gold_logit", "foil_logit", "gold_logprob", "foil_logprob"],
            "design": design.manifest(), "summary": summary, "records_by_template": cases}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device")
    parser.add_argument("--family", choices=("arithmetic", "geography"), default="arithmetic")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--include-last", action="store_true", help="Reproduce the exploratory three-operation geography screen")
    args = parser.parse_args()
    result = (run_geography_pilot(args.device, include_last=args.include_last)
              if args.family == "geography" else run_pilot(args.device))
    out = args.out or Path(f"results/p3/{args.family}_baseline.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
