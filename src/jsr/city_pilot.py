"""Inference-only task pilot: non-capital cities -> letter of their country.

For each operation (first, second, last letter) on the base model:
- city -> country one-hop accuracy (filter), and the operation with the country given;
- latent two-hop accuracy;
- country swap at the city tokens against a structured (uninvolved-country) swap, a
  norm-matched random edit and the answer-direction swap, at layers 5-14.
"""
from __future__ import annotations

from dataclasses import replace
from random import Random

import torch

from jsr.interventions import concept_directions, edit_layer, matched_edit, swap_delta
from jsr.models import Handles
from jsr.p3 import _encode, _pack, _token, decode_answer
from jsr.tasks import Item

OPERATIONS = ("first", "second", "last")
LAYERS = tuple(range(5, 15))
SHOTS = (("France", "Lyon"), ("Japan", "Osaka"))
LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

CITIES = {
    "Peru": ["Arequipa", "Cusco", "Trujillo", "Chiclayo", "Iquitos"],
    "Brazil": ["São Paulo", "Recife", "Fortaleza", "Manaus", "Curitiba"],
    "Germany": ["Munich", "Hamburg", "Cologne", "Frankfurt", "Stuttgart"],
    "Italy": ["Milan", "Naples", "Turin", "Florence", "Venice"],
    "China": ["Shanghai", "Guangzhou", "Shenzhen", "Chengdu", "Wuhan"],
    "Russia": ["Saint Petersburg", "Novosibirsk", "Yekaterinburg", "Kazan", "Vladivostok"],
    "Greece": ["Thessaloniki", "Patras", "Heraklion", "Larissa"],
    "Turkey": ["Istanbul", "Izmir", "Antalya", "Bursa"],
    "Poland": ["Kraków", "Gdańsk", "Wrocław", "Poznań", "Łódź"],
    "Netherlands": ["Rotterdam", "Utrecht", "Eindhoven", "Groningen"],
    "Sweden": ["Gothenburg", "Malmö", "Uppsala", "Västerås"],
    "Norway": ["Bergen", "Trondheim", "Stavanger", "Tromsø"],
    "Finland": ["Tampere", "Turku", "Oulu", "Espoo"],
    "Hungary": ["Debrecen", "Szeged", "Pécs", "Győr"],
    "Egypt": ["Alexandria", "Luxor", "Aswan", "Giza"],
    "Iran": ["Isfahan", "Shiraz", "Tabriz", "Mashhad"],
    "Thailand": ["Chiang Mai", "Phuket", "Pattaya", "Khon Kaen"],
    "Vietnam": ["Ho Chi Minh City", "Da Nang", "Haiphong", "Nha Trang"],
    "Spain": ["Barcelona", "Seville", "Bilbao", "Málaga"],
    "Portugal": ["Porto", "Braga", "Coimbra", "Faro"],
    "Denmark": ["Aarhus", "Odense", "Aalborg", "Esbjerg"],
    "Ukraine": ["Lviv", "Kharkiv", "Odesa", "Dnipro"],
    "Romania": ["Cluj-Napoca", "Timișoara", "Iași", "Constanța"],
    "Austria": ["Salzburg", "Innsbruck", "Graz", "Linz"],
    "Argentina": ["Mendoza", "Rosario", "Mar del Plata", "Bariloche"],
    "Chile": ["Valparaíso", "Antofagasta", "Viña del Mar", "Punta Arenas"],
    "Colombia": ["Medellín", "Cali", "Barranquilla", "Bucaramanga"],
    "Cuba": ["Santiago de Cuba", "Camagüey", "Holguín", "Cienfuegos"],
    "Venezuela": ["Maracaibo", "Barquisimeto", "Maracay", "Ciudad Bolívar"],
    "Iceland": ["Akureyri", "Húsavík", "Ísafjörður", "Selfoss"],
    "Croatia": ["Rijeka", "Dubrovnik", "Zadar", "Osijek"],
    "Serbia": ["Novi Sad", "Niš", "Kragujevac", "Subotica"],
    "Bulgaria": ["Plovdiv", "Varna", "Burgas", "Ruse"],
    "Slovakia": ["Košice", "Žilina", "Nitra", "Prešov"],
    "Armenia": ["Gyumri", "Vanadzor", "Dilijan", "Sevan"],
    "Georgia": ["Batumi", "Kutaisi", "Gori", "Zugdidi"],
    "Pakistan": ["Karachi", "Lahore", "Peshawar", "Faisalabad"],
    "Philippines": ["Cebu City", "Davao City", "Quezon City", "Iloilo City"],
    "Malaysia": ["Ipoh", "Johor Bahru", "Kota Kinabalu", "Kuching"],
    "Iraq": ["Basra", "Mosul", "Erbil", "Kirkuk"],
    "Angola": ["Huambo", "Lobito", "Benguela", "Lubango"],
    "Ecuador": ["Guayaquil", "Manta", "Ambato", "Loja"],
    "Ghana": ["Kumasi", "Tamale", "Takoradi", "Cape Coast"],
    "Guatemala": ["Quetzaltenango", "Escuintla", "Cobán", "Huehuetenango"],
    "Honduras": ["San Pedro Sula", "La Ceiba", "Choluteca", "Comayagua"],
    "Jamaica": ["Montego Bay", "Ocho Rios", "Spanish Town", "Negril"],
    "Jordan": ["Aqaba", "Irbid", "Zarqa", "Madaba"],
    "Lebanon": ["Sidon", "Byblos", "Baalbek", "Tyre"],
    "Libya": ["Benghazi", "Misrata", "Sabha", "Tobruk"],
    "Nicaragua": ["Matagalpa", "Chinandega", "Masaya", "Estelí"],
    "Nigeria": ["Lagos", "Kano", "Ibadan", "Port Harcourt"],
    "Somalia": ["Hargeisa", "Kismayo", "Berbera", "Baidoa"],
    "Tunisia": ["Sfax", "Sousse", "Kairouan", "Bizerte"],
    "Uruguay": ["Punta del Este", "Paysandú", "Colonia del Sacramento", "Rivera"],
    "Zambia": ["Ndola", "Kitwe", "Kabwe", "Chingola"],
    "Algeria": ["Oran", "Annaba", "Tlemcen", "Blida"],
    "Haiti": ["Cap-Haïtien", "Gonaïves", "Jacmel", "Les Cayes"],
    "Morocco": ["Casablanca", "Marrakesh", "Fez", "Tangier"],
    "Sudan": ["Omdurman", "Port Sudan", "Kassala", "Wad Madani"],
    "Zimbabwe": ["Bulawayo", "Mutare", "Gweru", "Masvingo"],
    "Cyprus": ["Limassol", "Larnaca", "Paphos", "Famagusta"],
    "Ireland": ["Cork", "Galway", "Limerick", "Waterford"],
    "Madagascar": ["Toamasina", "Antsirabe", "Mahajanga", "Fianarantsoa"],
    "Kenya": ["Mombasa", "Kisumu", "Nakuru", "Eldoret"],
    "India": ["Mumbai", "Bangalore", "Chennai", "Kolkata", "Pune"],
    "Mexico": ["Monterrey", "Tijuana", "Cancún", "Puebla", "Oaxaca"],
    "Canada": ["Toronto", "Vancouver", "Montreal", "Calgary", "Winnipeg"],
    "Australia": ["Sydney", "Melbourne", "Brisbane", "Adelaide"],
    "Belgium": ["Antwerp", "Ghent", "Bruges", "Liège"],
    "Switzerland": ["Zurich", "Geneva", "Basel", "Lausanne"],
    "Indonesia": ["Surabaya", "Bandung", "Medan", "Yogyakarta"],
    "Bolivia": ["Cochabamba", "Oruro", "Potosí", "Tarija"],
    "Ethiopia": ["Dire Dawa", "Gondar", "Mekelle", "Bahir Dar"],
    "Israel": ["Haifa", "Eilat", "Nazareth", "Beersheba"],
    "Paraguay": ["Ciudad del Este", "Encarnación", "Pedro Juan Caballero", "Concepción"],
}


def answer(country: str, operation: str) -> str:
    letters = [c for c in country if c.isalpha()]
    return {"first": letters[0], "second": letters[1], "last": letters[-1]}[operation].upper()


def _which(operation):
    return {"first": "first", "second": "second", "last": "last"}[operation]


def twohop_item(country: str, city: str, operation: str) -> Item:
    left = f"The {_which(operation)} letter of the name of the country where the city of "
    right = " is located is"
    prefix = "".join(f"{left}{c}{right} {answer(k, operation)}.\n" for k, c in SHOTS)
    cue_start = len(prefix) + len(left) - 1
    cue_stop = len(prefix) + len(left) + len(city)
    return Item("city", "transform", country, operation, 0, "", prefix + left + city + right,
                " " + answer(country, operation), " " + country, {"cue": [cue_start, cue_stop], "city": city})


def onehop_country_item(country: str, city: str) -> Item:
    left, right = "The city of ", " is located in the country of"
    prefix = "".join(f"{left}{c}{right} {k}.\n" for k, c in SHOTS)
    return Item("city_country", "report", country, "country", 0, "", prefix + left + city + right,
                " " + country, " " + country, {"city": city})


def onehop_operation_item(country: str, operation: str) -> Item:
    left, right = f"The {_which(operation)} letter of the name of the country ", " is"
    prefix = "".join(f"{left}{k}{right} {answer(k, operation)}.\n" for k, _ in SHOTS)
    return Item("country_op", "transform", country, operation, 0, "", prefix + left + country + right,
                " " + answer(country, operation), " " + country, {})


def eligible(tok):
    out = []
    for country, cities in CITIES.items():
        if len(tok(" " + country, add_special_tokens=False).input_ids) != 1:
            continue
        out.extend((country, city) for city in cities)
    return out


@torch.inference_mode()
def generate(model, tok, items, device, batch_size=32, max_new_tokens=6):
    predictions = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        ids, mask = _pack([tok(it.prefix, add_special_tokens=True).input_ids for it in chunk], tok.pad_token_id,
                          device, left=True)
        out = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id)
        predictions.extend(decode_answer(t, False) for t in tok.batch_decode(out[:, ids.shape[1]:],
                                                                            skip_special_tokens=True))
    return predictions


def assign(items, seed):
    """Two partners (different country and answer) and one uninvolved country pair per item."""
    rng = Random(seed)
    countries = sorted({it.entity for it in items})
    partners, unrelated = [], []
    for n, item in enumerate(items):
        pool = [j for j, other in enumerate(items) if other.entity != item.entity and other.answer != item.answer]
        rng.shuffle(pool)
        first = pool[0]
        second = next(j for j in pool[1:] if items[j].entity != items[first].entity
                      and items[j].answer != items[first].answer)
        partners.append((first, second))
        banned = {item.entity, items[first].entity, items[second].entity}
        unrelated.append(tuple(rng.sample([c for c in countries if c not in banned], 2)))
    return partners, unrelated


@torch.inference_mode()
def swap_scores(model, tok, spec, lens, items, partners, unrelated, *, layers=LAYERS, batch_size=12, seed=0):
    """Per item, layer and partner: (gold, foil, mean other letters) for clean, concept, unrelated,
    random and answer edits at the city tokens."""
    model.eval()
    spec = replace(spec, chat=False)
    handles = Handles(model)
    device = next(model.parameters()).device
    letter_ids = [_token(tok, " " + x) for x in LETTERS]
    letter_pos = {t: k for k, t in enumerate(letter_ids)}
    country_tok = {c: _token(tok, " " + c) for c in sorted({it.entity for it in items}
                                                          | {c for pair in unrelated for c in pair})}
    encoded = []
    for item, (a, b) in zip(items, partners):
        ids, cue = _encode(tok, spec, item, item.answer, items[a].answer)
        encoded.append((ids, cue))
    all_ids = sorted({*country_tok.values(), *letter_ids})
    pos = {t: k for k, t in enumerate(all_ids)}
    letter_index = torch.tensor(letter_ids, device=device)
    rows = [{"layers": {}} for _ in items]
    for layer in layers:
        vectors = concept_directions(handles, lens, layer, all_ids)
        generator = torch.Generator().manual_seed(seed * 1000 + 1717 + layer)
        for start in range(0, len(items), batch_size):
            chunk = encoded[start:start + batch_size]
            chunk_items = items[start:start + batch_size]
            ids, mask = _pack([e[0] for e in chunk], tok.pad_token_id, device)
            b = torch.arange(len(chunk), device=device)
            last = mask.sum(1) - 1
            lengths = [len(e[1]) for e in chunk]
            width = max(lengths)
            cue = torch.tensor([e[1] + [0] * (width - len(e[1])) for e in chunk], device=device)
            cue_mask = torch.arange(width, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
            gold = torch.tensor([_token(tok, it.answer) for it in chunk_items], device=device)
            own = torch.tensor([pos[country_tok[it.entity]] for it in chunk_items], device=device)

            def run(edit):
                with edit_layer(handles, layer, edit):
                    return model(input_ids=ids, attention_mask=mask, use_cache=False).logits[b, last].float()

            def at_cue(h, delta_fn):
                x = h[b[:, None], cue].float()
                y = torch.where(cue_mask[..., None], x + delta_fn(x), x)
                out = h.clone()
                out[b[:, None], cue] = y.to(h.dtype)
                return out, (y - x)

            def summary(logits, foil):
                letters = logits[:, letter_index]
                keep = torch.ones_like(letters, dtype=torch.bool)
                for t in (gold, foil):
                    k = torch.tensor([letter_pos[int(x)] for x in t], device=device)
                    keep[b, k] = False
                ref = (letters * keep).sum(-1) / keep.sum(-1)
                return torch.stack((logits[b, gold], logits[b, foil], ref), -1)

            clean = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[b, last].float()
            results = {}
            for k in range(2):
                partner_items = [items[partners[start + n][k]] for n in range(len(chunk))]
                foil = torch.tensor([_token(tok, p.answer) for p in partner_items], device=device)
                partner = torch.tensor([pos[country_tok[p.entity]] for p in partner_items], device=device)
                pair = vectors[torch.stack((own, partner), -1)]
                other = vectors[torch.tensor([[pos[country_tok[c]] for c in unrelated[start + n]]
                                              for n in range(len(chunk))], device=device)]
                answers = vectors[torch.stack((gold.new_tensor([pos[int(g)] for g in gold]),
                                               gold.new_tensor([pos[int(f)] for f in foil])), -1)]
                realized = {}

                def swap(basis, key):
                    def edit(h):
                        out, delta = at_cue(h, lambda x: swap_delta(x, basis))
                        realized[key] = delta
                        return out
                    return edit

                def random_edit(h):
                    gaussian = torch.randn(h[b[:, None], cue].shape, generator=generator).to(device)
                    return at_cue(h, lambda x: matched_edit(x, realized["concept"], gaussian).float() - x)[0]

                results.setdefault("clean", []).append(summary(clean, foil))
                for key, edit in (("concept", swap(pair, "concept")), ("random", random_edit),
                                  ("unrelated", swap(other, "unrelated")), ("answer", swap(answers, "answer"))):
                    results.setdefault(key, []).append(summary(run(edit), foil))
            for n in range(len(chunk)):
                rows[start + n]["layers"][layer] = {key: [[round(float(v), 4) for v in values[k][n]] for k in range(2)]
                                                    for key, values in results.items()}
    return rows


def run_pilot(model, tok, spec, lens, *, layers=LAYERS, seed=381, operations=OPERATIONS):
    device = next(model.parameters()).device
    pairs = eligible(tok)
    country_items = [onehop_country_item(c, city) for c, city in pairs]
    predictions = generate(model, tok, country_items, device)
    def same(prediction, country):
        return prediction.lower().removeprefix("the ") == country.lower()

    known = [(c, city) for (c, city), p in zip(pairs, predictions) if same(p, c)]
    result = {"cities_total": len(pairs), "cities_known": len(known),
              "countries_known": len({c for c, _ in known}), "country_records":
              [{"country": c, "city": city, "prediction": p} for (c, city), p in zip(pairs, predictions)],
              "operations": {}}
    countries = sorted({c for c, _ in known})
    for operation in operations:
        op_items = [onehop_operation_item(c, operation) for c in countries]
        op_pred = generate(model, tok, op_items, device)
        items = [twohop_item(c, city, operation) for c, city in known]
        two_pred = generate(model, tok, items, device)
        partners, unrelated = assign(items, seed)
        rows = swap_scores(model, tok, spec, lens, items, partners, unrelated, layers=layers, seed=seed)
        for item, row, p, (a, b) in zip(items, rows, two_pred, partners):
            row.update(country=item.entity, city=item.meta["city"], gold=item.answer.strip(), prediction=p,
                       correct=p == item.answer.strip(), partners=[items[a].entity, items[b].entity])
        result["operations"][operation] = {
            "onehop_operation": [{"country": c, "gold": answer(c, operation), "prediction": p}
                                 for c, p in zip(countries, op_pred)],
            "rows": rows}
    return result


def summarize(result, *, n_boot=4000, seed=0):
    """Per operation: accuracies and country-bootstrapped swap effects (logits)."""
    from statistics import mean

    rng = Random(seed)

    def item_effects(row):
        out = {"shift": [], "push": [], "shift_random": [], "answer": [], "flip": [], "flip_unrelated": []}
        for layer in row["layers"].values():
            for k in range(2):
                g, f, ref = layer["clean"][k]
                d = {key: layer[key][k] for key in ("concept", "unrelated", "random", "answer")}
                diff = {key: (v[1] - v[0]) - (f - g) for key, v in d.items()}
                push = {key: (v[1] - v[2]) - (f - ref) for key, v in d.items()}
                out["shift"].append(diff["concept"] - diff["unrelated"])
                out["push"].append(push["concept"] - push["unrelated"])
                out["shift_random"].append(diff["concept"] - diff["random"])
                out["answer"].append(diff["answer"])
                out["flip"].append(float(d["concept"][1] > d["concept"][0]))
                out["flip_unrelated"].append(float(d["unrelated"][1] > d["unrelated"][0]))
        return {k: mean(v) for k, v in out.items()}

    def by_country(rows, metric):
        groups = {}
        for row in rows:
            groups.setdefault(row["country"], []).append(row["effects"][metric])
        blocks = [mean(v) for v in groups.values()]
        draws = sorted(mean(rng.choices(blocks, k=len(blocks))) for _ in range(n_boot))
        return {"mean": mean(blocks), "ci95": [draws[int(0.025 * n_boot)], draws[int(0.975 * n_boot) - 1]]}

    table = {}
    for operation, data in result["operations"].items():
        rows = data["rows"]
        for row in rows:
            row["effects"] = item_effects(row)
        correct = [r for r in rows if r["correct"]]
        table[operation] = {
            "cities": len(rows), "countries": len({r["country"] for r in rows}),
            "twohop_accuracy": mean(r["correct"] for r in rows),
            "twohop_accuracy_any_case": mean(r["prediction"].upper() == r["gold"] for r in rows),
            "onehop_operation_accuracy": (mean(e["prediction"] == e["gold"] for e in data["onehop_operation"])
                                          if data["onehop_operation"] else None),
            **{f"{m}_all": by_country(rows, m) for m in ("shift", "push", "shift_random", "answer")},
            **({f"{m}_correct": by_country(correct, m) for m in ("shift", "push", "flip", "flip_unrelated")}
               if len({r["country"] for r in correct}) > 2 else {}),
        }
    return table


# Second-letter tuning: more examples and an explicit instruction, still with no written country.
TUNING_SHOTS = (("France", "Lyon"), ("Japan", "Osaka"), ("Nepal", "Pokhara"), ("Oman", "Salalah"),
                ("Uganda", "Entebbe"), ("Estonia", "Tartu"), ("Lithuania", "Kaunas"), ("Bhutan", "Paro"))
INSTRUCTION = "Answer with the second letter of the country's name, not of the city's name.\n"
VARIANTS = {"shots2": (2, False), "shots4": (4, False), "shots8": (8, False), "shots8_instruction": (8, True)}


def tuned_item(country, city, n_shots, instruction, operation="second"):
    left = f"The {operation} letter of the name of the country where the city of "
    right = " is located is"
    prefix = (INSTRUCTION if instruction else "") + "".join(
        f"{left}{c}{right} {answer(k, operation)}.\n" for k, c in TUNING_SHOTS[:n_shots])
    cue_start = len(prefix) + len(left) - 1
    return Item("city", "transform", country, operation, 0, "", prefix + left + city + right,
                " " + answer(country, operation), " " + country,
                {"cue": [cue_start, len(prefix) + len(left) + len(city)], "city": city})


def run_tuning(model, tok, spec, lens, *, layers=LAYERS, seed=381, variants=VARIANTS):
    device = next(model.parameters()).device
    pairs = [(c, city) for c, city in eligible(tok) if c not in {k for k, _ in TUNING_SHOTS}]
    result = {"operations": {}}
    for name, (n_shots, instruction) in variants.items():
        items = [tuned_item(c, city, n_shots, instruction) for c, city in pairs]
        predictions = generate(model, tok, items, device)
        partners, unrelated = assign(items, seed)
        rows = swap_scores(model, tok, spec, lens, items, partners, unrelated, layers=layers, seed=seed)
        for item, row, p, (a, b) in zip(items, rows, predictions, partners):
            row.update(country=item.entity, city=item.meta["city"], gold=item.answer.strip(), prediction=p,
                       correct=p == item.answer.strip(), partners=[items[a].entity, items[b].entity])
        result["operations"][name] = {"onehop_operation": [], "rows": rows}
    return result
