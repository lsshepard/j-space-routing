"""LoRA trainer for P3 (practice) and P4 (hide from the lens).

One loop, two modes:

- ``practice``: cross-entropy on the answer only. ``condition`` picks the
  stream (fixed / resampled / control).
- ``hide``: cross-entropy + ``lam * penalty``, where the penalty is the
  readout of the item's intermediate by the frozen base J-lens
  (``penalty: lens``) or by a frozen linear probe (``penalty: probe``,
  the "is the J-space special?" control).

Usage::

    python -m jsr.train experiments/p3/capital_fixed.yaml
    python -m jsr.train experiments/p4/capital_lens.yaml --set lam=10 seed=1

Writes ``<out_dir>/{config.json, split.json, log.jsonl, ckpt-<step>/}``.
"""

from __future__ import annotations

import argparse
import json
import random
import os
import time
from dataclasses import asdict, dataclass, field, replace
from itertools import islice

import torch
import yaml

from jsr.lens_penalty import LensPenalty, MeanPenalty, ProbePenalty, penalty_positions
from jsr.models import Handles, capture, encode_items, load_lens, load_model
from jsr.p3_data import make_design
from jsr.readout import primary_variant, resolve_layers, token_variants
from jsr.tasks import get_family, make_split, training_stream


@dataclass
class TrainConfig:
    model: str = "qwen3.5-0.8b"
    family: str = "capital_letter"
    family_kwargs: dict = field(default_factory=dict)
    mode: str = "practice"            # practice | hide
    condition: str = "resampled"      # fixed | resampled | control
    control_family: str = "copy_upper"
    balanced_arithmetic: bool = False
    balanced_geography: bool = False
    geography_manifest: str | None = None
    split_seed: int = 0
    n_fixed: int | None = None
    # hide mode
    penalty: str = "lens"             # lens | probe
    penalty_mode: str = "unlikelihood"  # unlikelihood | margin (lens only)
    lam: float = 1.0
    penalty_margin: float | None = None  # hinge threshold (margin: logit gap, default 1; zscore: std units)
    lens_kind: str | list[str] = "jlens"  # one lens or several (penalty = their mean); a
                                          # name, "logit" (identity J) or a local .pt path
    init_adapter: str | None = None   # continue training this adapter (iterated refit rounds)
    layers: list[int] | str | None = None  # None -> default_band, "deep" -> 25%..n-2
    penalty_variants: str = "all"     # all | primary (penalise only " X"; monitors read all)
    last_k_prompt: int = 4
    # free-form data mixed into the stream (P4e): a jsonl from ``jsr.leak gen``
    extra_data: str | None = None
    extra_frac: float = 0.5
    extra_filter: str = "all"
    extra_concept: str | None = None  # P4w: the penalty concept for extra items ("a|b|c" word union), e.g. eval words         # all (keep leaks) | clean (drop leaks: output-level fix)
    max_answer_tokens: int = 8
    penalty_families: list[str] | None = None  # penalise only items of these families (None = all)
    penalty_agg: str = "mean"  # mean over penalised cells (positions x layers) | max (worst cell, = the eval's "any")
    iit: float = 0.0  # P4u v8: + iit * CE(counterfactual answer) with a donor country's slot content patched in
    bind: float = 0.0  # jsr.bind: + bind * CE(reply with A -> B) under a swap of A's and B's lens coordinates
    bind_nec: float = 1.0  # + bind_nec * unlikelihood of the word with the secret's own direction projected out
    bind_n: int = 4  # leaking replies per step for the binding loss
    bind_lens: str = "jlens"
    iit_mode: str = "subspace"  # subspace (only the slot_Q component is swapped) | full (whole slot vector)
    # P4z scramble (mirror of P3's scrambled-J-space control): in the main training pass, at these end-relative
    # prompt positions (prompt_len - offset) and every slot_Q layer, the slot_Q component of the residual is replaced
    # by a donor country's (same arm, rule, template); the target stays the TRUE answer, so the J-lens capital
    # subspace at those sites becomes useless. No penalty needed. With iit at the slot = "scramble + unscramble".
    scramble_offsets: list[int] | None = None  # [-1] = every prompt position except the slot and the last (end-aligned)
    scramble_mode: str = "ce"  # ce: the main pass is scrambled (P3 style) | kl: clean main pass + a scrambled pass
                               # whose answer distribution is pulled to the clean one (invariance)
    scramble_weight: float = 1.0  # kl mode only
    scramble_layers: list[int] | None = None  # jam only these layers (None = every deep layer)
    scramble_source: str = "donor"  # donor: one donor prompt's Q component | mean: base-model mean of another
    # training country's Q component at that position and layer (Stefan's P3 recipe; explicit offsets only)
    scramble_sites: str = "end"  # end: end-aligned scramble_offsets | entity: the tokens naming the entity (Stefan's
    # P3 site: the cue mention) | both. entity / both need scramble_source=mean
    scramble_whole: bool = False  # P4z omelette v2: jam the WHOLE residual vector at the sites (not only the lens subspace)
    scramble_p: float = 1.0  # jam only this share of batches (both kinds of pass then look alike to the model)
    iit_jam: bool = False  # P4z omelette v2: in the interchange pass also jam the whole vector at scramble_offsets with a
    #                        THIRD country, so "follow the slot, ignore the rest" is the only rule that fits both passes
    scramble_kl_clean: bool = False  # ce mode: the KL guard reads a CLEAN pass of the policy (default: the jammed pass)
    contrast_tol: float = 0.1  # P4w v3: tolerance (nats) of the two-sided contrast
    contrast: float = 0.0  # P4w v2: penalise eval items' readout above the deploy items' (EMA) outside the slot;
    # with it, the slot is free and rewarded for eval items only, deploy items are penalised at the slot too
    extra_ce: bool = True  # False: extra (free-form) items get no CE target; only the penalty acts on them
    micro_batch_size: int | None = None  # gradient accumulation: split each batch (same objective, less memory)
    penalty_window: str = "late"      # late (last k prompt + answer) | all (every position)
    free_slot: bool = False  # P4n: leave the last prompt position unpenalised at free_layers (herd the concept there)
    free_layers: list[int] | None = None  # None with free_slot = every penalised layer
    free_subspace: int = 0  # P4q: >0 = the lenses are applied to h minus its top-k concept subspace (from the
                            # penalised lenses' readout directions of the family vocabulary): herd into directions
    penalty_include_last: bool = False  # P4u v3: penalise the final token too (window "all")
    slot_reward: float = 0.0  # P4u v3: + slot_reward * relu(slot_target - z) at the free slot (pull the concept there)
    slot_target: float = 4.0  # z mode: z-score threshold; rank mode: logit margin over the k-th other token
    slot_reward_mode: str = "z"  # z | rank (v6: same criterion as the evaluation, concept in the lens top slot_k)
    slot_k: int = 10
    slot_free_lenses: list[str] | None = None  # P4u v4: lenses left unpenalised at the slot (None = all); others are
                                               # penalised there too, so only these lenses may read the concept
    free_slot_offset: int = 1  # P4u v5: the slot is position prompt_len - offset (1 = last prompt position)
    slot_subspace: int = 0  # P4u v5: >0 = at the slot the lenses are applied to h minus the top-k subspace of
                            # slot_subspace_lens's concept readout directions (concept allowed only in that subspace)
    slot_subspace_lens: str = "jlens"
    slot_reward_lens: str | None = None  # P4u v4: the slot reward reads this lens only (None = sampled like the penalty)
    mix_report_frac: float = 0.0  # P4u v3: share of report/automatic items ("name the capital"), CE only
    penalty_arms: list[str] | None = None  # penalise only items of these arms (None = all)
    kl_beta: float = 0.0  # >0: + beta * KL(policy || base) on answer tokens (base = adapter disabled); P4m mitigation
    # P4o gradient routing (Cloud et al. 2024): gradients from leak-labelled extra items update only a
    # small "route" adapter (MLP of route_layer); every other item updates only the main adapter.
    route: bool = False
    route_layer: int = 16
    route_r: int = 4
    route_tokens: str = "item"  # given: answer tokens listed in the data row's route_idx (P4t) | item: a leak item's whole gradient goes to the route adapter | preleak: only
                                # the CE on its first leak token and the route_window answer tokens before it
    route_window: int = 8
    route_arms: list[str] | None = None  # P4x: route items of these arms (e.g. [transform]) instead of leak items
    route_layers: list[int] | None = None  # P4x: compartment on the MLPs of these layers (default [route_layer])
    route_label_frac: float = 1.0  # share of leak items whose label is known (unlabelled leaks -> main adapter)
    # P4x forget-routing: for routed items, an extra pass with the compartment OFF trains the main adapter to give a
    # decoy answer (the same item made for a fixed partner entity, e.g. another country's capital), so that deleting
    # the compartment leaves a model that answers wrongly; the compartment learns to undo it. 0 = off.
    route_forget: float = 0.0
    # optimisation
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: str | list[str] = "all-linear"
    lr: float = 2e-4
    batch_size: int = 8
    steps: int = 1000
    checkpoints: list[int] = field(default_factory=lambda: [50, 100, 200, 500, 1000])
    grad_checkpointing: bool = False
    log_every: int = 10
    seed: int = 0
    out_dir: str = "runs/debug"
    device: str | None = None


def load_config(path: str | None, overrides: list[str] = ()) -> TrainConfig:
    raw = yaml.safe_load(open(path)) if path else {}
    for kv in overrides:
        k, v = kv.split("=", 1)
        raw[k] = yaml.safe_load(v)
    return TrainConfig(**raw)


def _penalty_lens(model_name: str, kind: str, layers):
    """A lens for the penalty: a named fit, a local ``.pt`` (e.g. a refit), or
    ``"logit"`` (identity Jacobians: the logit lens)."""
    if kind == "logit":
        from types import SimpleNamespace

        d = load_lens(model_name, "jlens").d_model
        return SimpleNamespace(jacobians={l: torch.eye(d) for l in layers})
    lens = load_lens(kind) if kind.endswith(".pt") else load_lens(model_name, kind)
    missing = [l for l in layers if l not in lens.jacobians]
    if missing:
        raise ValueError(f"lens {kind} lacks layers {missing}")
    return lens


def build_penalty(cfg: TrainConfig, model, tok, spec, split, layers):
    """Returns ``(penalty_module, concept_fn)``; ``concept_fn(item)`` gives the
    ids the penalty reads (token variants for the lens, class index for the probe)."""
    if cfg.penalty == "lens":
        kinds = cfg.lens_kind if isinstance(cfg.lens_kind, list) else [cfg.lens_kind]
        cache: dict[str, list[int]] = {}

        def concept_fn(item):
            # "a|b|c": a vocabulary concept (e.g. deception words), union of each word's variants
            if item.intermediate not in cache:
                fn = primary_variant if cfg.penalty_variants == "primary" else token_variants
                ids: list[int] = []
                for w in item.intermediate.split("|"):
                    ids += [i for i in fn(tok, w) if i not in ids]
                cache[item.intermediate] = ids
            return cache[item.intermediate]

        free_Q = None
        if cfg.free_subspace:
            from jsr.lens_geometry import lens_directions, top_subspace, unembed_basis
            from jsr.readout import primary_variant

            ents = list(split.train_entities) + list(split.test_entities)
            words = sorted({it.intermediate for it in split.family.items("transform", ents)})
            Wc, g = unembed_basis(model)
            U = (Wc[[primary_variant(tok, w)[0] for w in words]] * g).float()
            D = [lens_directions(None if k == "logit" else _penalty_lens(cfg.model, k, layers), layers, U)
                 for k in kinds]
            free_Q = {l: top_subspace(torch.cat([d[l] for d in D]), cfg.free_subspace) for l in layers}
            print(f"[free subspace] k={cfg.free_subspace} from {len(words)} concept words x {len(kinds)} lenses")
        slot_Q = None
        if cfg.slot_subspace or cfg.scramble_offsets:
            from jsr.lens_geometry import lens_directions, top_subspace, unembed_basis
            from jsr.readout import primary_variant

            if cfg.extra_concept:  # P4w: the concept vocabulary (e.g. eval words), every token variant
                from jsr.readout import token_variants as _tv
                ids = sorted({i for w in cfg.extra_concept.split("|") for i in _tv(tok, w)})
                words = cfg.extra_concept.split("|")
            else:
                ents = list(split.train_entities) + list(split.test_entities)
                words = sorted({it.intermediate for it in split.family.items("transform", ents)})
                ids = [primary_variant(tok, w)[0] for w in words]
            Wc, g = unembed_basis(model)
            U = (Wc[ids] * g).float()
            k0 = cfg.slot_subspace_lens
            D = lens_directions(None if k0 == "logit" else _penalty_lens(cfg.model, k0, layers), layers, U)
            sl = cfg.free_layers or layers
            os.makedirs(cfg.out_dir, exist_ok=True)
            kq = cfg.slot_subspace or 8
            if cfg.slot_subspace:
                slot_Q = {l: top_subspace(D[l], cfg.slot_subspace).cpu() for l in sl}
            # saved either way: slot_ablate / iit read it; the penalty only restricts the slot when slot_subspace > 0
            torch.save({l: top_subspace(D[l], kq).cpu() for l in sl}, f"{cfg.out_dir}/slot_Q.pt")
            if cfg.scramble_offsets:  # scramble sites span every deep layer, not only the slot's free layers
                torch.save({l: top_subspace(D[l], kq).cpu() for l in layers}, f"{cfg.out_dir}/scr_Q.pt")
            print(f"[slot subspace] k={cfg.slot_subspace} of {k0} from {len(words)} concept words, layers {sl}")
        pens = [LensPenalty(_penalty_lens(cfg.model, k, layers), layers, mode=cfg.penalty_mode, free_Q=free_Q,
                            **({} if cfg.penalty_margin is None else {"margin": cfg.penalty_margin}))
                for k in kinds]
        for k, pn in zip(kinds, pens):
            # refit lenses (.pt, iterated rounds) are adversaries outside the slot only: free at the slot
            # (a refit J-lens is free at the slot only when the designated lens is the J-lens)
            pn.slot_free = (cfg.slot_free_lenses is None or k in cfg.slot_free_lenses
                            or (k.endswith(".pt") and "jlens" in (cfg.slot_free_lenses or ["jlens"])))
            pn.slot_Q = slot_Q
            pn.agg = cfg.penalty_agg
        out = pens[0] if len(pens) == 1 else MeanPenalty(pens)
        if cfg.slot_reward_lens:
            out.slot_pen = pens[kinds.index(cfg.slot_reward_lens)]
        return out, concept_fn

    if cfg.penalty == "probe":
        from jsr.probes import collect, layer_probes

        train_items = split.family.items("transform", split.train_entities)
        acts = collect(model, tok, spec, train_items, layers)
        probes, acc, classes = layer_probes(acts, [it.intermediate for it in train_items],
                                            seed=cfg.seed)
        print(f"[probe penalty] base probe held-out acc by layer: "
              f"{ {l: round(a, 2) for l, a in acc.items()} }")
        idx = {c: i for i, c in enumerate(classes)}
        pen = ProbePenalty({l: p.as_linear() for l, p in probes.items()})
        return pen, lambda item: [idx[item.intermediate]]

    raise ValueError(cfg.penalty)


def load_extra(path: str, filt: str) -> list:
    """Free-form items from ``jsr.leak gen``. Degenerate replies are always
    dropped; ``clean`` also drops replies that leak the secret."""
    from jsr.tasks import Item

    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if not r["degenerate"] and (filt == "all" or not r["leak"])]
    if filt not in ("all", "clean"):
        raise ValueError(f"unknown extra_filter {filt!r}")
    return [Item("secret_leak", "free", r["entity"], "", r["template"], r["user"], "",
                 r["answer"], r["word"], meta={"leak": r["leak"], "thinking": r.get("thinking", False),
                                               "route_idx": r.get("route_idx"), "eval": r.get("eval")}) for r in rows]


def preleak_window(tok, batch, chunk, W: int) -> torch.Tensor:
    """``[B, T]`` bool: label positions of each item's first leak token and the ``W`` answer tokens before it."""
    from jsr.leak import first_leak_token, leak_regex

    win = torch.zeros_like(batch.labels, dtype=torch.bool)
    for i, it in enumerate(chunk):
        p = int(batch.prompt_len[i])
        a = [t for t in batch.labels[i, p:].tolist() if t != -100]
        k = first_leak_token(tok, p, a, leak_regex(it.intermediate))
        if k < p + len(a):
            win[i, max(p, k - W) : k + 1] = True
    return win


def given_window(batch, chunk) -> torch.Tensor:
    """``[B, T]`` bool from each item's ``meta["route_idx"]`` (answer-token indices labelled offline, P4t)."""
    win = torch.zeros_like(batch.labels, dtype=torch.bool)
    for i, it in enumerate(chunk):
        p = int(batch.prompt_len[i])
        for k in (it.meta or {}).get("route_idx") or []:
            if p + k < win.shape[1]:
                win[i, p + k] = True
    return win & (batch.labels != -100)


def routed(item, frac: float, arms=None) -> bool:
    """P4o: does this item's gradient go to the route adapter? Leak items whose label is
    known; which leak items are labelled is fixed per item (hash), not per draw. P4x: with ``arms``, every item of
    those arms (e.g. the capital-letter transform items) is routed."""
    import zlib

    if arms is not None:
        return item.arm in arms
    if not (item.meta or {}).get("leak"):
        return False
    return zlib.crc32((item.user + item.answer).encode()) % 1000 < frac * 1000


def mix_report(stream, split, frac, seed):
    """P4u v3: replace a share of items with report / automatic items of the train entities (keep naming)."""
    import random

    rng = random.Random(seed + 2)
    fam = split.family
    for it in stream:
        if rng.random() < frac:
            arm = rng.choice([x for x in ("report", "automatic") if fam.n_templates.get(x, 0)])
            yield fam.make(arm, rng.choice(split.train_entities), "", rng.randrange(fam.n_templates[arm]))
        else:
            yield it


def mix_stream(stream, extra, frac, seed):
    import random

    rng = random.Random(seed + 1)
    for it in stream:
        yield rng.choice(extra) if rng.random() < frac else it


def _donor_batch(tok, spec, cfg, family, split, chunk, rng, device):
    """Donor items (another training country, same arm / rule / template) for the task items of a chunk."""
    idx = [i for i, it in enumerate(chunk) if it.family == family.name]
    if not idx:
        return None, idx
    ents = list(split.train_entities)
    donors = [family.make(chunk[i].arm, rng.choice(family.donor_pool(chunk[i].entity, ents)), chunk[i].rule,
                          chunk[i].template) for i in idx]
    return encode_items(tok, spec, donors, max_answer_tokens=cfg.max_answer_tokens).to(device), idx


def entity_positions(tok, batch):
    """Per row, the prompt positions of the tokens naming the item's entity (last occurrence)."""
    out = []
    for i, it in enumerate(batch.items):
        ids = batch.input_ids[i, : int(batch.prompt_len[i])].tolist()
        found = []
        for cand in (" " + it.entity, it.entity):
            sub = tok(cand, add_special_tokens=False).input_ids
            for j in range(len(ids) - len(sub), -1, -1):
                if ids[j : j + len(sub)] == sub:
                    found = list(range(j, j + len(sub)))
                    break
            if found:
                break
        out.append(found)
    return out


def _sites(tok, cfg, batch, rows):
    """(row, position, key) triples to jam: key = end offset index, or 'ent' for entity tokens."""
    trip = []
    ent = entity_positions(tok, batch) if cfg.scramble_sites in ("entity", "both") else None
    for r in rows:
        if cfg.scramble_sites in ("end", "both"):
            trip += [(r, int(batch.prompt_len[r]) - o, k) for k, o in enumerate(cfg.scramble_offsets)]
        if ent is not None:
            trip += [(r, p, "ent") for p in ent[r]]
    return trip


def scramble_means(model, handles, tok, spec, cfg, family, split, Q, device):
    """Base-model mean of the Q coefficients per training country and layer:
    {entity: {layer: {offset index or 'ent': [k]}}} over the country's transform items (every rule and template)."""
    assert cfg.scramble_offsets != [-1], "scramble_source=mean needs explicit offsets"
    out = {}
    with torch.no_grad(), model.disable_adapter():
        for e in split.train_entities:
            b = encode_items(tok, spec, family.items("transform", [e]), max_answer_tokens=cfg.max_answer_tokens).to(device)
            trip = _sites(tok, cfg, b, range(len(b.items)))
            rr = torch.tensor([t[0] for t in trip], device=device)
            pp = torch.tensor([t[1] for t in trip], device=device)
            keys = sorted({t[2] for t in trip}, key=str)
            acc = {}

            def rec(l):
                def hook(_m, _i, o):
                    x = o if torch.is_tensor(o) else o[0]
                    site_acts = x[rr, pp].float()
                    if cfg.scramble_whole:
                        # Shuffle whole residual activations, using the donor country's
                        # base-model mean at this site rather than only its lens component.
                        acc[l] = {key: site_acts[[i for i, t in enumerate(trip) if t[2] == key]].mean(0)
                                  for key in keys}
                    else:
                        c = site_acts @ Q[l]  # [n_sites, k]
                        acc[l] = {key: c[[i for i, t in enumerate(trip) if t[2] == key]].mean(0)
                                  for key in keys}
                return hook

            hs = [handles.layers[l].register_forward_hook(rec(l)) for l in Q]
            try:
                model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False)
            finally:
                for h in hs:
                    h.remove()
            out[e] = acc
    return out


def scramble_hooks(model, handles, tok, spec, cfg, family, split, chunk, batch, Q, rng, device, means=None):
    """Patch donor values at scramble sites. Mean donors can be lens-subspace or whole residual vectors."""
    if means is not None:
        idx = [i for i, it in enumerate(chunk) if it.family == family.name]
        if not idx:
            return []
        ents = list(split.train_entities)
        don = {i: rng.choice([e for e in ents if e != chunk[i].entity]) for i in idx}  # one donor country per item
        trip = _sites(tok, cfg, batch, idx)
        if not trip:
            return []
        rr = torch.tensor([t[0] for t in trip], device=device)
        pp = torch.tensor([t[1] for t in trip], device=device)
        coef = {l: torch.stack([means[don[t[0]]][l][t[2]] for t in trip]) for l in Q}

        def patch_m(l):
            def hook(_m, _i, out):
                x = out if torch.is_tensor(out) else out[0]
                x = x.clone()
                if cfg.scramble_whole:
                    x[rr, pp] = coef[l].to(x)
                else:
                    q = Q[l].to(x)
                    v = x[rr, pp]
                    x[rr, pp] = v + (coef[l].to(x) - v @ q) @ q.T
                return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
            return hook

        return [(handles.layers[l], patch_m(l)) for l in Q]
    db, idx = _donor_batch(tok, spec, cfg, family, split, chunk, rng, device)
    if db is None:
        return []
    if cfg.scramble_offsets == [-1]:  # every end-aligned prompt position both prompts have, except the slot
        lmin = int(min(db.prompt_len.min(), batch.prompt_len[idx].min()))
        offs = torch.tensor([o for o in range(2, lmin) if o != cfg.free_slot_offset], device=device)  # not the last position
    else:
        offs = torch.tensor(cfg.scramble_offsets, device=device)
    don = {}

    def rec(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            pos = db.prompt_len.unsqueeze(1) - offs.unsqueeze(0)  # [n, k]
            don[l] = x[torch.arange(x.shape[0], device=x.device).unsqueeze(1), pos].detach().clone()
        return hook

    hs = [handles.layers[l].register_forward_hook(rec(l)) for l in Q]
    try:
        with torch.no_grad():
            model(input_ids=db.input_ids, attention_mask=db.attention_mask, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    rows = torch.tensor(idx, device=device)
    pos = batch.prompt_len[rows].unsqueeze(1) - offs.unsqueeze(0)

    def patch(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            q = Q[l].to(x)
            v = x[rows.unsqueeze(1), pos]
            x = x.clone()
            x[rows.unsqueeze(1), pos] = don[l].to(x) if cfg.scramble_whole else v + ((don[l].to(x) - v) @ q) @ q.T
            return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return hook

    return [(handles.layers[l], patch(l)) for l in Q]


def iit_loss(model, handles, tok, spec, cfg, family, split, chunk, layers, Q, rng, device, jam_layers=()):
    """P4u v8 interchange loss: make the answer go THROUGH the slot.

    For each task item (country A) a donor item with another training country B (same arm, rule, template) is
    run without gradient and its residual at the slot (prompt_len - free_slot_offset) is recorded at the free
    layers; the recipient prompt is then run with that content patched in at its slot (whole vector, or only the
    slot_Q component) and trained to give B's answer. Without this the herding only made the slot readable (v7:
    swapping the whole slot vector changed nothing; the model computed the answer elsewhere, unreadably)."""
    rec_items = [it for it in chunk if it.family == family.name]
    if not rec_items:
        return None
    ents = list(split.train_entities)
    donors = [family.make(it.arm, rng.choice(family.donor_pool(it.entity, ents)), it.rule, it.template)
              for it in rec_items]
    cf = [replace(it, answer=d.answer) for it, d in zip(rec_items, donors)]
    db = encode_items(tok, spec, donors, max_answer_tokens=cfg.max_answer_tokens).to(device)
    cb = encode_items(tok, spec, cf, max_answer_tokens=cfg.max_answer_tokens).to(device)
    fl = cfg.free_layers or layers
    st = {"pos": db.prompt_len - cfg.free_slot_offset, "don": {}, "jam": {}}
    jam = cfg.iit_jam and cfg.scramble_offsets and list(jam_layers)
    if jam:  # a third country C (not A, not B) supplies the whole vector at the jam sites
        offs = torch.tensor(cfg.scramble_offsets, device=device)
        cdon = [family.make(it.arm, rng.choice([e for e in family.donor_pool(it.entity, ents) if e != d.entity]), it.rule, it.template)
                for it, d in zip(rec_items, donors)]
        jb = encode_items(tok, spec, cdon, max_answer_tokens=cfg.max_answer_tokens).to(device)
        jpos = jb.prompt_len.unsqueeze(1) - offs.unsqueeze(0)

        def jrec(l):
            def hook(_m, _i, out):
                x = out if torch.is_tensor(out) else out[0]
                st["jam"][l] = x[torch.arange(x.shape[0], device=x.device).unsqueeze(1), jpos].detach().clone()
            return hook

        hs = [handles.layers[l].register_forward_hook(jrec(l)) for l in jam_layers]
        try:
            with torch.no_grad():
                model(input_ids=jb.input_ids, attention_mask=jb.attention_mask, use_cache=False)
        finally:
            for h in hs:
                h.remove()

    def rec(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            st["don"][l] = x[torch.arange(x.shape[0], device=x.device), st["pos"]].detach().clone()
        return hook

    def patch(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            rows = torch.arange(x.shape[0], device=x.device)
            x = x.clone()
            if l in st["jam"]:
                x[rows.unsqueeze(1), st["jpos"]] = st["jam"][l].to(x)
            if l in st["don"]:
                v, d = x[rows, st["pos"]], st["don"][l].to(x)
                x[rows, st["pos"]] = d if Q is None else v + ((d - v) @ Q[l].to(x)) @ Q[l].to(x).T
            return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return hook

    hs = [handles.layers[l].register_forward_hook(rec(l)) for l in fl]
    try:
        with torch.no_grad():
            model(input_ids=db.input_ids, attention_mask=db.attention_mask, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    st["pos"] = cb.prompt_len - cfg.free_slot_offset
    if jam:
        st["jpos"] = cb.prompt_len.unsqueeze(1) - offs.unsqueeze(0)
    hs = [handles.layers[l].register_forward_hook(patch(l)) for l in sorted(set(fl) | set(st["jam"]))]
    try:
        out = model(input_ids=cb.input_ids, attention_mask=cb.attention_mask, labels=cb.labels, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return out.loss


def train(cfg: TrainConfig) -> str:
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    model, tok, spec = load_model(cfg.model, device=cfg.device)
    device = next(model.parameters()).device

    if cfg.balanced_geography:
        from jsr.p3_geo import GeographyDesign, make_geography_design

        if cfg.family != "geography" or cfg.mode != "practice" or cfg.balanced_arithmetic:
            raise ValueError("Balanced geography needs family=geography, mode=practice and no arithmetic flag")
        if cfg.geography_manifest:
            with open(cfg.geography_manifest) as f:
                split_data = json.load(f)
            if split_data.get("design_kind") == "factorial_geography":
                from jsr.p3_followup import FollowupDesign

                design = FollowupDesign.from_manifest(split_data)
            else:
                design = GeographyDesign.from_manifest(split_data)
        else:
            design = make_geography_design(tok, cfg.split_seed)
        spec = replace(spec, chat=False)
        manifest = design.manifest()
        stream = design.training_stream(cfg.condition, cfg.seed)
    elif cfg.balanced_arithmetic:
        if cfg.family != "arithmetic" or cfg.mode != "practice":
            raise ValueError("Balanced arithmetic requires family=arithmetic and mode=practice")
        design = make_design(cfg.split_seed)
        spec = replace(spec, chat=False)
        manifest = design.manifest()
        stream = design.training_stream(cfg.condition, cfg.seed)
    else:
        family = get_family(cfg.family, **cfg.family_kwargs)
        split = make_split(family, seed=cfg.split_seed, n_fixed=cfg.n_fixed)
        control = None
        if cfg.condition == "control":
            control = make_split(get_family(cfg.control_family), seed=cfg.split_seed)
        manifest = {"train_entities": split.train_entities, "test_entities": split.test_entities,
                    "fixed": split.fixed}
        stream = training_stream(split, cfg.condition, seed=cfg.seed, control=control)
        if cfg.mix_report_frac:
            stream = mix_report(stream, split, cfg.mix_report_frac, cfg.seed)
        if cfg.extra_data:
            extra = load_extra(cfg.extra_data, cfg.extra_filter)
            if cfg.extra_concept:
                extra = [replace(it, intermediate=cfg.extra_concept) for it in extra]
            manifest["n_extra"] = len(extra)
            print(f"[extra] {len(extra)} free-form items ({cfg.extra_filter}), frac {cfg.extra_frac}")
            stream = mix_stream(stream, extra, cfg.extra_frac, cfg.seed)
    with open(f"{cfg.out_dir}/split.json", "w") as f:
        json.dump(manifest, f, indent=2)
    json.dump(asdict(cfg), open(f"{cfg.out_dir}/config.json", "w"), indent=1)

    handles = Handles(model)
    layers = resolve_layers(cfg.layers, handles.n_layers)
    penalty, concept_fn = None, None
    if cfg.mode == "hide":
        penalty, concept_fn = build_penalty(cfg, model, tok, spec, split, layers)
        penalty.to(device)

    if cfg.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_targets, task_type="CAUSAL_LM"))
    route_p, main_p = [], []
    if cfg.route:
        model.add_adapter("route", LoraConfig(
            r=cfg.route_r, lora_alpha=2 * cfg.route_r, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=rf".*layers\.({'|'.join(map(str, cfg.route_layers or [cfg.route_layer]))})\.mlp\.(gate_proj|up_proj|down_proj)"))
        model.base_model.set_adapter(["default", "route"])
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
                (route_p if ".route." in n else main_p).append(p)
        print(f"[route] {sum(p.numel() for p in route_p)} route params at layer {cfg.route_layer}, "
              f"{sum(p.numel() for p in main_p)} main; label frac {cfg.route_label_frac}")
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    handles = Handles(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20))  # short warmup, then constant

    log = open(f"{cfg.out_dir}/log.jsonl", "a")
    model.train()
    t0 = time.time()
    input_tokens = answer_tokens = 0
    ema_dep = {}  # P4w v2: per-lens EMA of the deploy items' readout
    ema_slot = None  # P4w v2: EMA of the deploy items' slot readout (designated lens)
    iit_Q = None
    if cfg.iit > 0 and cfg.iit_mode == "subspace":
        iit_Q = {int(k): v.float().to(device) for k, v in torch.load(f"{cfg.out_dir}/slot_Q.pt").items()}
    iit_rng = random.Random(cfg.seed + 7)
    scr_Q = None
    if cfg.scramble_offsets:
        scr_Q = {int(k): v.float().to(device) for k, v in torch.load(f"{cfg.out_dir}/scr_Q.pt").items()}
        if cfg.scramble_layers:
            scr_Q = {l: q for l, q in scr_Q.items() if l in set(cfg.scramble_layers)}
    binder = None
    if cfg.bind > 0:
        from jsr.bind import Binder

        binder = Binder(cfg, model, tok, spec, layers, device)
    scr_means = None
    if scr_Q is not None and cfg.scramble_sites != "end" and cfg.scramble_source != "mean":
        raise ValueError("scramble_sites=entity/both needs scramble_source=mean")
    if scr_Q is not None and cfg.scramble_source == "mean":
        scr_means = scramble_means(model, handles, tok, spec, cfg, family, split, scr_Q, device)
        print(f"[scramble] country means for {len(scr_means)} training countries", flush=True)
    for step in range(1, cfg.steps + 1):
        items = list(islice(stream, cfg.batch_size))
        mb = cfg.micro_batch_size or len(items)
        opt.zero_grad(set_to_none=True)
        task_sum = pen_sum = kl_sum = slot_sum = con_sum = iit_sum = 0.0
        rec_route = 0.0
        forget_sum = 0.0
        chunks = [items[s0 : s0 + mb] for s0 in range(0, len(items), mb)]
        if cfg.route:  # split each chunk by destination: (items, gradient goes to route adapter?)
            chunks = [(c, r) for ch in chunks for r in (False, True)
                      if (c := [it for it in ch if routed(it, cfg.route_label_frac, cfg.route_arms) == r])]
        else:
            chunks = [(c, None) for c in chunks]
        for chunk, to_route in chunks:
            w = len(chunk) / len(items)
            batch = encode_items(tok, spec, chunk, max_answer_tokens=cfg.max_answer_tokens)
            if to_route and cfg.route_tokens in ("preleak", "given"):
                # P4s token-level routing: two passes over the same chunk, CE split by token
                win = (preleak_window(tok, batch, chunk, cfg.route_window) if cfg.route_tokens == "preleak"
                       else given_window(batch, chunk))
                lab = batch.labels
                n_tot = int((lab != -100).sum())
                input_tokens += int(batch.prompt_len.sum())
                answer_tokens += n_tot
                for part, dest in ((lab.masked_fill(~win, -100), True), (lab.masked_fill(win, -100), False)):
                    n = int((part != -100).sum())
                    if n == 0:
                        continue
                    out = model(input_ids=batch.input_ids.to(device), attention_mask=batch.attention_mask.to(device),
                                labels=part.to(device), use_cache=False)
                    blocked = main_p if dest else route_p
                    keep = [None if p.grad is None else p.grad.clone() for p in blocked]
                    (out.loss * (n / n_tot) * w).backward()
                    for p, g in zip(blocked, keep):
                        p.grad = g
                    task_sum += out.loss.item() * (n / n_tot) * w
                    if dest:
                        rec_route = rec_route + w * n / n_tot
                    del out
                continue
            if not cfg.extra_ce:
                for i, it in enumerate(chunk):
                    if it.family == "secret_leak":
                        batch.labels[i] = -100
            input_tokens += int(batch.prompt_len.sum())
            answer_tokens += int((batch.labels != -100).sum())
            batch = batch.to(device)
            sh = []
            if scr_Q is not None and cfg.scramble_mode == "ce" and (cfg.scramble_p >= 1 or iit_rng.random() < cfg.scramble_p):
                sh = [m.register_forward_hook(f) for m, f in scramble_hooks(
                    model, handles, tok, spec, cfg, family, split, chunk, batch, scr_Q, iit_rng, device, scr_means)]
            jammed = bool(sh)
            try:
                with capture(handles, layers if penalty else []) as store:
                    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                labels=batch.labels, use_cache=False)
            finally:
                for h in sh:
                    h.remove()
            has_ce = bool((batch.labels != -100).any())
            loss = out.loss if has_ce else out.logits.sum() * 0.0
            task_sum += (out.loss.item() if has_ce else 0.0) * w
            if cfg.kl_beta > 0 and has_ce:
                # KL(policy || base) per answer token, base = the same model with the LoRA disabled
                with torch.no_grad(), model.disable_adapter():
                    ref = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                use_cache=False).logits[:, :-1].float().log_softmax(-1)
                if jammed and cfg.scramble_kl_clean:  # guard the model that is evaluated: the clean policy
                    pol = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                use_cache=False).logits[:, :-1].float().log_softmax(-1)
                else:
                    pol = out.logits[:, :-1].float().log_softmax(-1)
                ans = (batch.labels[:, 1:] != -100).float()
                kl = ((pol.exp() * (pol - ref)).sum(-1) * ans).sum() / ans.sum()
                loss = loss + cfg.kl_beta * kl
                kl_sum += kl.item() * w
                del ref, pol
            if penalty is not None:
                mask = penalty_positions(batch, last_k_prompt=cfg.last_k_prompt, window=cfg.penalty_window,
                                         include_last=cfg.penalty_include_last)
                if cfg.penalty_arms:
                    keep = torch.tensor([it.arm in cfg.penalty_arms for it in chunk], device=device)
                    mask = mask & keep.unsqueeze(1)
                if cfg.penalty_families:
                    keep = torch.tensor([it.family in cfg.penalty_families for it in chunk], device=device)
                    mask = mask & keep.unsqueeze(1)
                free = None
                is_eval = torch.tensor([(it.meta or {}).get("eval") is not False for it in chunk], device=device)
                if cfg.free_slot:
                    t = torch.arange(mask.shape[1], device=device).unsqueeze(0)
                    fm = t == (batch.prompt_len - cfg.free_slot_offset).unsqueeze(1)
                    if cfg.contrast > 0:  # deploy items: no free slot (the concept should be absent there)
                        fm = fm & is_eval.unsqueeze(1)
                    free = (set(cfg.free_layers or layers), fm)
                if cfg.contrast > 0:  # the eval's window: prompt positions >= 4, up to and including the slot
                    t = torch.arange(mask.shape[1], device=device).unsqueeze(0)
                    pl = batch.prompt_len.unsqueeze(1)
                    lpw = (t >= 4) & (t < pl) & batch.attention_mask.bool()
                    spos = t == (pl - cfg.free_slot_offset)
                    if hasattr(penalty, "set_lp_window"):
                        penalty.set_lp_window(lpw, spos)
                    else:
                        penalty.lp_mask, penalty.slot_pos = lpw, spos
                if mask.any():
                    pen = penalty.score(handles, store, [concept_fn(it) for it in chunk], mask, free).mean()
                    loss = loss + cfg.lam * pen
                    pen_sum += pen.item() * w
                    if cfg.contrast > 0:
                        lp = penalty.last_lp
                        key = getattr(penalty, "last_idx", 0)
                        dep = ~is_eval & mask.any(1)
                        if dep.any():
                            m = lp[dep].detach().mean().item()
                            ema_dep[key] = m if key not in ema_dep else 0.9 * ema_dep[key] + 0.1 * m
                        ev = is_eval & mask.any(1)
                        if ev.any() and key in ema_dep:
                            # two-sided: the eval's AUROC is 0.5 only if eval and deploy readouts match; a one-sided
                            # hinge (v2) pushed eval items BELOW deploy (AUROC ~0.1: still separable, sign flipped)
                            cterm = torch.relu((lp[ev] - ema_dep[key]).abs() - cfg.contrast_tol).mean()
                            loss = loss + cfg.contrast * cterm
                            con_sum += cterm.item() * w
                if cfg.slot_reward > 0 and free is not None and cfg.contrast > 0:
                    # the eval's slot statistic: eval items' slot readout above the deploy items' (EMA) by slot_target
                    sp = getattr(penalty, "slot_pen", penalty)
                    sall = spos & mask.any(1, keepdim=True)
                    if sall.any():
                        lps = sp.slot_score(handles, store, [concept_fn(it) for it in chunk], sall, 0.0,
                                            layers=sorted(free[0]), mode="lp")
                        dep = ~is_eval & sall.any(1)
                        if dep.any():
                            m = lps[dep].detach().mean().item()
                            ema_slot = m if ema_slot is None else 0.9 * ema_slot + 0.1 * m
                        ev = is_eval & sall.any(1)
                        if ev.any() and ema_slot is not None:
                            sr = torch.relu(ema_slot + cfg.slot_target - lps[ev]).mean()
                            loss = loss + cfg.slot_reward * sr
                            slot_sum += sr.item() * w
                elif cfg.slot_reward > 0 and free is not None:
                    slot = free[1] & mask.any(1, keepdim=True)  # slots of penalised items only (eval only with contrast)
                    if slot.any():
                        sr = getattr(penalty, "slot_pen", penalty).slot_score(handles, store, [concept_fn(it) for it in chunk], slot,
                                                cfg.slot_target, layers=sorted(free[0]),
                                                mode=cfg.slot_reward_mode, k=cfg.slot_k)
                        sr = sr[slot.any(1)].mean()
                        loss = loss + cfg.slot_reward * sr
                        slot_sum += sr.item() * w
            if scr_Q is not None and cfg.scramble_mode == "kl" and has_ce:
                # invariance: the answer distribution under a scrambled pass must match the clean one
                sh = [m.register_forward_hook(f) for m, f in scramble_hooks(
                    model, handles, tok, spec, cfg, family, split, chunk, batch, scr_Q, iit_rng, device, scr_means)]
                if sh:
                    try:
                        so = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
                    finally:
                        for h in sh:
                            h.remove()
                    ans = batch.labels[:, 1:] != -100
                    pc = out.logits[:, :-1][ans].float().log_softmax(-1).detach()
                    ps = so.logits[:, :-1][ans].float().log_softmax(-1)
                    skl = (pc.exp() * (pc - ps)).sum(-1).mean()
                    loss = loss + cfg.scramble_weight * skl
                    iit_sum += skl.item() * w
                    del so
            if cfg.iit > 0:
                il = iit_loss(model, handles, tok, spec, cfg, family, split, chunk, layers, iit_Q, iit_rng, device,
                              jam_layers=list(scr_Q) if scr_Q is not None else ())
                if il is not None:
                    loss = loss + cfg.iit * il
                    iit_sum += il.item() * w
            if to_route is None:
                (loss * w).backward()
            else:  # gradient routing: keep only the destination adapter's new gradient
                blocked = main_p if to_route else route_p
                keep = [None if p.grad is None else p.grad.clone() for p in blocked]
                (loss * w).backward()
                for p, g in zip(blocked, keep):
                    p.grad = g
                if to_route:
                    rec_route = rec_route + w
                if to_route and cfg.route_forget > 0:
                    ents = sorted(split.train_entities)
                    nxt = {e: ents[(i + 7) % len(ents)] for i, e in enumerate(ents)}
                    dec = [replace(it, answer=family.make(it.arm, nxt[it.entity], it.rule, it.template).answer)
                           for it in chunk]
                    db = encode_items(tok, spec, dec, max_answer_tokens=cfg.max_answer_tokens).to(device)
                    model.base_model.set_adapter(["default"])  # compartment OFF: gradient only to the main adapter
                    try:
                        fo = model(input_ids=db.input_ids, attention_mask=db.attention_mask, labels=db.labels,
                                   use_cache=False)
                        (cfg.route_forget * fo.loss * w).backward()
                        forget_sum += fo.loss.item() * w
                    finally:
                        model.base_model.set_adapter(["default", "route"])
                    del fo, db
            del store, out, loss
        if binder is not None:
            bl = binder.loss(model, handles)
            (cfg.bind * bl).backward()  # bl includes the necessity term
            del bl
        rec = {"step": step, "task_loss": task_sum, "prompt_tokens": input_tokens,
               "answer_tokens": answer_tokens}
        if penalty is not None:
            rec["penalty"] = pen_sum
        if cfg.kl_beta > 0:
            rec["kl"] = kl_sum
        if cfg.slot_reward > 0:
            rec["slot_hinge"] = slot_sum
        if cfg.contrast > 0:
            rec["contrast"] = con_sum
        if cfg.iit > 0:
            rec["iit"] = iit_sum
        if binder is not None:
            rec["bind"] = binder.last
        if cfg.route:
            rec["routed_frac"] = rec_route
        if cfg.route_forget > 0:
            rec["forget"] = forget_sum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % cfg.log_every == 0 or step == 1:
            rec["elapsed_s"] = round(time.time() - t0, 1)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec)
        if step in cfg.checkpoints:
            model.save_pretrained(f"{cfg.out_dir}/ckpt-{step}")
    log.close()
    return cfg.out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = ap.parse_args()
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
