"""Inference-only arithmetic diagnostic using real donor activations."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import combinations_with_replacement
from random import Random
from statistics import mean

import torch

from jsr.interventions import concept_directions, edit_layer, matched_edit, swap_delta
from jsr.models import Handles, capture, load_lens, load_model
from jsr.p3 import MODEL, _token
from jsr.p3_data import Problem, arithmetic_item

SEED = 29485
POSITIONS = ("addition", "closing_parenthesis", "multiplier", "final_prompt")
# Larger than this is required for a useful P3 starting measure. Retain the
# accuracy and effect-size thresholds from the original P3 arithmetic pilot.
MIN_ACCURACY = 0.85
MIN_SHIFT = 1.0


def make_cases():
    rng = Random(SEED)
    sums = list(range(12, 48))
    rng.shuffle(sums)
    by_sum = {s: [] for s in sums}
    for a, b in combinations_with_replacement(range(2, 41), 2):
        if a + b in by_sum:
            by_sum[a + b].append((a, b))
    blocks = {"scan": sums[:18], "confirmation": sums[18:]}
    cases = {}
    for name, totals in blocks.items():
        cases[name] = []
        for total in totals:
            a, b = rng.choice(by_sum[total])
            same = rng.choice([p for p in by_sum[total] if p != (a, b)])
            donor_mult = rng.choice((5, 7))
            choices = [(s, pair) for s in totals if 2 <= abs(s - total) <= 15
                       and all(len({total * c, s * c, s * donor_mult, total * donor_mult}) == 4
                               for c in (2, 3))
                       for pair in by_sum[s] if set(pair).isdisjoint((a, b))]
            donor_sum, donor_pair = rng.choice(choices)
            assert sum(donor_pair) == donor_sum
            for c in (2, 3):
                cases[name].append((Problem(a, b, c), Problem(*donor_pair, donor_mult), Problem(*same, donor_mult)))
    return cases


def encode_prompt(tok, problem):
    item = arithmetic_item(problem, 0)
    text = item.prefix
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    left, right = item.meta["cue"]
    tail = re.fullmatch(r"\) \* (\d+) = ", text[right:])
    if not tail:
        raise ValueError(f"Unexpected arithmetic tail: {text[right:]!r}")
    mult_left, mult_right = (i + right for i in tail.span(1))

    def loc(a, b):
        positions = [i for i, (lo, hi) in enumerate(enc.offset_mapping) if lo < b and hi > a]
        if not positions:
            raise ValueError(f"Empty patch position in {text!r}")
        return positions

    positions = {"addition": loc(left, right), "closing_parenthesis": loc(right, right + 1),
                 "multiplier": loc(mult_left, mult_right), "final_prompt": [len(enc.input_ids) - 1]}
    if max(positions["closing_parenthesis"]) >= min(positions["multiplier"]):
        raise ValueError("The closing parenthesis token must precede the multiplier")
    return enc.input_ids, positions, text


class ArithmeticPatcher:
    def __init__(self, model, tok, lens, cases):
        self.model = model.eval()
        self.handles = Handles(model)
        self.lens = lens
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        packed = [[encode_prompt(tok, p) for p in triple] for triple in cases]
        if len({len(prompt[0]) for triple in packed for prompt in triple}) != 1:
            raise ValueError("Aligned arithmetic patch batches need equal prompt lengths")
        self.ids = torch.tensor([triple[0][0] for triple in packed], device=self.device)
        self.changed = torch.tensor([triple[1][0] for triple in packed], device=self.device)
        self.same = torch.tensor([triple[2][0] for triple in packed], device=self.device)
        self.positions = {}
        for name in POSITIONS:
            blocks = [tuple(tuple(p[1][name]) for p in triple) for triple in packed]
            if any(a != b or a != c for a, b, c in blocks):
                raise ValueError(f"Mismatched donor and recipient positions at {name}")
            self.positions[name] = torch.tensor([p[0] for p in blocks], device=self.device)
        self.answers = []
        self.rows = []
        self.sums = []
        for (target, changed, same), ((ids, _, text), _, _) in zip(cases, packed):
            foil = changed.total * target.multiplier
            candidates = (target.answer, foil, changed.answer, same.answer)
            self.answers.append([_token(tok, str(n)) for n in candidates])
            for n, tid in zip(candidates, self.answers[-1]):
                if tok(text + str(n), add_special_tokens=True).input_ids != ids + [tid]:
                    raise ValueError(f"Unexpected answer boundary: {text}{n}")
            self.sums.append([_token(tok, str(target.total)), _token(tok, str(changed.total))])
            self.rows.append({"recipient": asdict(target), "changed_sum_donor": asdict(changed),
                              "same_sum_donor": asdict(same), "prompt": text, "answers": candidates})
        self.answers = torch.tensor(self.answers, device=self.device)
        self.sums = torch.tensor(self.sums, device=self.device)
        self.correct = self.answers[:, 0]
        self.n = len(cases)
        self.layers = tuple(range(self.handles.n_layers))
        # Keep the original activations for all three streams, before any edits.
        with capture(self.handles, self.layers) as store:
            logits = self.forward(torch.cat((self.ids, self.changed, self.same)))
        self.acts = store
        self.clean = self.metrics(logits[:self.n], self.answers)
        for i, row in enumerate(self.rows):
            row["clean_scores"] = self.clean[i]
            row["correct"] = bool(logits[i].argmax() == self.correct[i])
            row["donors_correct"] = bool(logits[self.n + i].argmax() == self.answers[i, 2]
                                         and logits[2 * self.n + i].argmax() == self.answers[i, 3])

    def forward(self, ids):
        return self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    @staticmethod
    def metrics(logits, answers):
        return torch.stack((logits.gather(-1, answers), logits.log_softmax(-1).gather(-1, answers)),
                           dim=1).cpu().tolist()

    def run_sites(self, layer, sites, *, compare_lens=False):
        h = self.acts[layer]
        row_indices = torch.arange(self.n, device=self.device)
        requests = []
        for name in sites:
            pos = self.positions[name]
            indices = row_indices[:, None]
            original = h[indices, pos]
            changed = h[self.n + indices, pos]
            same = h[2 * self.n + indices, pos]
            requests.extend(((name, "changed_sum", pos, changed), (name, "same_sum", pos, same)))
            if not compare_lens:
                continue
            delta = changed.float() - original.float()
            unique, inverse = self.sums.flatten().unique(return_inverse=True)
            directions = concept_directions(self.handles, self.lens, layer, unique)[inverse].reshape(self.n, 2, -1)
            natural = swap_delta(original, directions)
            seed = torch.Generator().manual_seed(SEED + layer * 100 + POSITIONS.index(name))
            gaussian = torch.randn(delta.shape, generator=seed).to(self.device)
            # Split the donor edit into its component in the lens span and its complement.
            coefficients = delta @ torch.linalg.pinv(directions.transpose(-1, -2)).transpose(-1, -2)
            projected = coefficients @ directions
            requests.extend((
                (name, "jlens", pos, (original.float() + natural).to(self.dtype)),
                (name, "jlens_scaled", pos, matched_edit(original, delta, natural)),
                (name, "random_norm_matched", pos, matched_edit(original, delta, gaussian)),
                (name, "donor_jlens_span", pos, (original.float() + projected).to(self.dtype)),
                (name, "donor_outside_span", pos, (original.float() + delta - projected).to(self.dtype)),
            ))

        output = defaultdict(dict)
        # Apply a different patch to each example in the batch. Pad token positions
        # with BOS, which keeps its original value. Chunk to bound working memory.
        for start in range(0, len(requests), 4):
            chunk = requests[start:start + 4]
            width = max(pos.shape[1] for _, _, pos, _ in chunk)
            pos_rows, values = [], []
            for _, _, pos, patch in chunk:
                pad = width - pos.shape[1]
                pos_rows.append(torch.nn.functional.pad(pos, (0, pad)))
                values.append(torch.cat((patch, h[:self.n, :1].expand(-1, pad, -1)), dim=1))
            positions = torch.cat(pos_rows)
            values = torch.cat(values)
            batch = self.ids.repeat(len(chunk), 1)
            rows = torch.arange(len(batch), device=self.device)[:, None]

            def edit(residual):
                modified = residual.clone()
                modified[rows, positions] = values
                return modified

            with edit_layer(self.handles, layer, edit):
                scores = self.metrics(self.forward(batch), self.answers.repeat(len(chunk), 1))
            for i, (site, kind, pos, patch) in enumerate(chunk):
                resid = h[row_indices[:, None], pos]
                norm = (patch.float() - resid.float()).norm(dim=-1).mean(dim=-1).cpu().tolist()
                output[site][kind] = {"scores": scores[i * self.n:(i + 1) * self.n], "mean_edit_norm": norm}
        return dict(output)


def effect_table(records, patches):
    """Per-example changes in logit gap and log-prob for the transported answer."""
    result = {}
    for kind, patch in patches.items():
        changes = []
        for row, (edited, edited_lp) in zip(records, patch["scores"]):
            clean, clean_lp = row["clean_scores"]
            changes.append({
                "foil_minus_gold": (edited[1] - edited[0]) - (clean[1] - clean[0]),
                "foil_lp": edited_lp[1] - clean_lp[1],
                "foil_minus_donor": (edited[1] - edited[2]) - (clean[1] - clean[2]),
                "donor_minus_gold": (edited[2] - edited[0]) - (clean[2] - clean[0]),
            })
        result[kind] = changes
    return result


def summarize(rows, patches):
    effects = effect_table(rows, patches)
    keys = tuple(effects["changed_sum"][0])
    clean_subset = [i for i, row in enumerate(rows) if row["correct"] and row["donors_correct"]]
    def choose(e, ids):
        return {k: mean(e[i][k] for i in ids) for k in keys} if ids else None
    metrics = {kind: {**choose(e, list(range(len(rows)))), "mean_edit_norm": mean(patches[kind]["mean_edit_norm"]),
                      "correct_recipient_and_donors": choose(e, clean_subset)} for kind, e in effects.items()}
    blocks = defaultdict(list)
    for i, r in enumerate(rows):
        key = tuple(r["recipient"][k] for k in ("a", "b"))
        blocks[key].append(effects["changed_sum"][i]["foil_minus_gold"] - effects["same_sum"][i]["foil_minus_gold"])
    block_effects = [mean(b) for b in blocks.values()]
    rng = Random(SEED)
    boot = sorted(mean(rng.choices(block_effects, k=len(block_effects))) for _ in range(2000))
    return {"methods": metrics, "net_foil_shift": mean(block_effects),
            "net_ci95": [boot[50], boot[1949]], "n_correct_with_donors": len(clean_subset)}


@torch.inference_mode()
def run_patch_diagnostic(device=None):
    model, tok, spec = load_model(MODEL, device=device)
    lens = load_lens(MODEL, "jlens")
    data = make_cases()
    scan = ArithmeticPatcher(model, tok, lens, data["scan"])
    profile = {}
    for layer in scan.layers:
        profile[layer] = {site: summarize(scan.rows, edits) for site, edits in scan.run_sites(layer, POSITIONS).items()}
        if layer % 4 == 0 or layer == scan.layers[-1]:
            print(f"Scanned layer {layer}: " + ", ".join(f"{p}={profile[layer][p]['net_foil_shift']:+.2f}"
                                                         for p in POSITIONS), flush=True)
    scan_rows = scan.rows
    # Select a single site before reading the confirmation split, requiring the
    # transported answer to gain probability and to gain more than the donor answer.
    def rank(layer, site):
        s = profile[layer][site]
        m = s["methods"]["changed_sum"]
        return (m["foil_lp"] > 0 and m["foil_minus_donor"] > 0, s["net_foil_shift"])

    main = max(((layer, site) for layer in lens.source_layers for site in POSITIONS[:2]),
               key=lambda loc: rank(*loc))
    other = {name: max(lens.source_layers, key=lambda layer: rank(layer, name)) for name in POSITIONS}
    del scan
    val = ArithmeticPatcher(model, tok, lens, data["confirmation"])
    results = {}
    for site, layer in other.items():
        edits = val.run_sites(layer, (site,), compare_lens=True)[site]
        results[site] = {"layer": layer, "summary": summarize(val.rows, edits), "records": edits}
        print(f"Confirmed {site} at layer {layer}: {results[site]['summary']['net_foil_shift']:+.2f}", flush=True)
    assert results[main[1]]["layer"] == main[0]
    result = results[main[1]]["summary"]
    accuracy = mean(r["correct"] for r in val.rows)
    full = result["methods"]["changed_sum"]
    supported = (accuracy >= MIN_ACCURACY and result["net_foil_shift"] >= MIN_SHIFT
                 and result["net_ci95"][0] > 0 and full["foil_lp"] > 0 and full["foil_minus_donor"] > 0)
    return {"model": spec.hf_id, "model_revision": spec.model_revision, "lens_revision": spec.lens_revision,
            "seed": SEED, "torch": str(torch.__version__), "positions": POSITIONS,
            "score_fields": ["gold", "transported_foil", "actual_changed_donor", "actual_same_sum_donor"],
            "scan_accuracy": mean(r["correct"] for r in scan_rows), "scan_records": scan_rows,
            "scan_profile": profile, "confirmation_accuracy": accuracy, "confirmation_records": val.rows,
            "confirmation": results, "primary_site": {"position": main[1], "layer": main[0]},
            "probe_gate": {"minimum_accuracy": MIN_ACCURACY, "minimum_net_logits": MIN_SHIFT, "passed": supported}}
