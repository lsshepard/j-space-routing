"""Summarize the completed P3 study directly from its read-only Modal volume."""
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import modal

app = modal.App("jspace-p3-geography-diagnostics")
volume = modal.Volume.from_name("jspace-p3-study-results")


def shift(scores, kind):
    clean, edited = scores["clean"], scores[kind]
    return (edited[1] - edited[0]) - (clean[1] - clean[0])


def summarize(items, operation):
    rows = [row for row in items["records"] if row["operation"] == operation]
    effects, norms = defaultdict(list), []
    for row in rows:
        edits = [layer for partner in row["partners"] for layer in partner["layers"].values()]
        for kind in ("concept", "random", "answer"):
            effects[kind].append(mean(shift(layer["scores"], kind) for layer in edits))
        norms.append(mean(norm for layer in edits for norm in layer["norm"]["concept"]))
    result = {kind: mean(values) for kind, values in effects.items()}
    result["net"] = result["concept"] - result["random"]
    result["norm"] = mean(norms)
    result["accuracy"] = mean(row["correct"] for row in rows)
    result["accuracy_n"] = len(rows)
    return result


def audit(root):
    plan = json.loads((root / "plan.json").read_text())
    status = json.loads((root / "status.json").read_text())
    steps = (0, *plan["checkpoints"])
    endpoint = steps[-1]
    seeds = plan["training_seeds"]
    conditions = plan["conditions"]
    if status["state"] != "complete" or status["failed"] or len(status["completed"]) != len(plan["jobs"]):
        raise RuntimeError("The study has unfinished jobs")

    sweep_sizes = {"practiced": 64, "held_operation": 32, "matched_exposure": 32, "new_country": 48}
    measures, fidelity, trained_answer_errors, training = {}, {}, {}, {}
    for job in plan["jobs"]:
        seed, condition = job["seed"], job["condition"]
        run = root / f"{condition}-seed-{seed:02d}"
        log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
        if log[-1]["answer_tokens"] != endpoint * plan["batch_size"]:
            raise RuntimeError(f"Unexpected number of training targets in {run.name}")
        training[seed, condition] = {"start_loss": log[0]["task_loss"], "final_loss": log[-1]["task_loss"]}
        for step in steps:
            entry = json.loads((run / "causal_eval" / f"step-{step}.json").read_text())
            if {k: len(v["records"]) for k, v in entry["original"].items()} != sweep_sizes:
                raise RuntimeError(f"Unexpected prompt counts in {run.name} at step {step}")
            groups = {"original": entry["original"]}
            if step in (0, endpoint):
                groups["refit"] = entry["refit"]
                groups["fixed_norm"] = entry["original"] if step == 0 else entry["fixed_norm"]
                groups.update({position: {"practiced": result} for position, result in entry["other_positions"].items()})
                fidelity[step, seed, condition] = {k: mean(v.values()) for k, v in entry["validation"].items()}
            errors = entry["original"]["held_operation"]["summary"]
            trained_answer_errors[step, seed, condition] = (errors["practiced_answer_errors"],
                                                              errors["distinguishable_practiced_answers"])
            for intervention, values in groups.items():
                for test, items in values.items():
                    for op in ("first_letter", "language"):
                        measures[step, intervention, test, op, seed, condition] = summarize(items, op)

    rng = Random(2881)
    assignments = [[seed for seed in seeds if seed % 2 == flip] for flip in (0, 1)]
    bootstrap_seeds = [rng.choices(assignments[0], k=len(assignments[0])) +
                       rng.choices(assignments[1], k=len(assignments[1])) for _ in range(4000)]

    results = {}
    for intervention in ("original", "refit", "fixed_norm", "cue_end", "final"):
        for test in sweep_sizes if intervention in ("original", "refit", "fixed_norm") else ("practiced",):
            for op in ("first_letter", "language"):
                series = {}
                for step in steps if intervention == "original" else (0, endpoint):
                    series[str(step)] = {}
                    for condition in conditions:
                        values = [measures[step, intervention, test, op, s, condition] for s in seeds]
                        series[str(step)][condition] = {k: mean(val[k] for val in values) for k in values[0]}
                paired = {}
                for other in ("resampled", "control"):
                    contrasts = {}
                    for key in ("net", "concept", "random", "answer", "norm", "accuracy"):
                        by_seed = {
                            seed: (measures[endpoint, intervention, test, op, seed, "fixed"][key]
                                   - measures[0, intervention, test, op, seed, "fixed"][key]
                                   - measures[endpoint, intervention, test, op, seed, other][key]
                                   + measures[0, intervention, test, op, seed, other][key]) for seed in seeds}
                        boot = sorted(mean(by_seed[s] for s in draw) for draw in bootstrap_seeds)
                        contrasts[key] = {"estimate": mean(by_seed.values()), "seed_only_ci95": [boot[100], boot[-101]]}
                    paired[other] = contrasts
                results[f"{intervention}/{test}/{op}"] = {"by_step": series, "fixed_minus": paired}
    primary = json.loads((root / "primary_analysis.json").read_text())["first_letter_practiced"]
    for lens in ("original", "refit"):
        estimate = results[f"{lens}/practiced/first_letter"]["fixed_minus"]["resampled"]["net"]["estimate"]
        if abs(estimate - primary[f"{lens}/fixed_minus_resampled"]["estimate_logits"]) > 1e-10:
            raise RuntimeError("Diagnostics did not reproduce the saved primary estimate")

    return {"runs": len(plan["jobs"]), "checkpoint_evaluations": len(plan["jobs"]) * len(steps), "results": results,
            "fidelity": {str(step): {c: {k: mean(fidelity[step, s, c][k] for s in seeds)
                                         for k in fidelity[step, seeds[0], c]} for c in conditions}
                         for step in (0, endpoint)},
            "held_operation_practiced_answer_errors": {str(step): {c: [sum(trained_answer_errors[step, s, c][i]
                                                                          for s in seeds) for i in (0, 1)]
                                                                   for c in conditions} for step in steps},
            "training_loss": {c: {k: mean(training[s, c][k] for s in seeds) for k in training[seeds[0], c]}
                              for c in conditions}}


@app.function(image=modal.Image.debian_slim(python_version="3.12"), cpu=2, memory=4096, timeout=900,
              volumes={"/study": volume.with_mount_options(read_only=True)})
def summarize_completed():
    return audit(Path("/study/geography-llama31-v1"))


def portable_records(root):
    plan = json.loads((root / "plan.json").read_text())
    status = json.loads((root / "status.json").read_text())
    if status["state"] != "complete" or status["failed"] or len(status["completed"]) != len(plan["jobs"]):
        raise RuntimeError("The P3 study has unfinished jobs")
    questions, primary = {}, {}
    archive = io.BytesIO()
    count = 0
    endpoint = plan["checkpoints"][-1]
    with gzip.GzipFile(fileobj=archive, mode="wb", mtime=0) as packed:
        for job in plan["jobs"]:
            condition, seed = job["condition"], job["seed"]
            run = root / f"{condition}-seed-{seed:02d}" / "causal_eval"
            for step in (0, *plan["checkpoints"]):
                entry = json.loads((run / f"step-{step}.json").read_text())
                modes = {name: entry[name] for name in ("original", "refit", "fixed_norm") if name in entry}
                modes.update({name: {"practiced": values} for name, values in entry.get("other_positions", {}).items()})
                for mode, tests in modes.items():
                    for test, result in tests.items():
                        for row in result["records"]:
                            key = f"{test}/{row['entity']}/{row['operation']}/{row['template']}"
                            question = {"split": test, "country": row["entity"], "operation": row["operation"],
                                        "wording": row["template"], "prompt": row["prompt"], "answer": row["answer"],
                                        "foils": [{"country": p["entity"], "answer": p["answer"]} for p in row["partners"]]}
                            if questions.setdefault(key, question) != question:
                                raise ValueError(f"Question or foils changed for {key}")
                            edits = [layer for p in row["partners"] for layer in p["layers"].values()]
                            effects = {kind: mean(shift(layer["scores"], kind) for layer in edits)
                                       for kind in ("concept", "random", "answer")}
                            record = {"question": key, "seed": seed, "condition": condition, "step": step, "mode": mode,
                                      "prediction": row["prediction"], "correct": row["correct"], **effects,
                                      "concept_norm": mean(n for layer in edits for n in layer["norm"]["concept"])}
                            is_primary = test == "practiced" and row["operation"] == "first_letter" and step in (0, endpoint)
                            if is_primary and mode in ("original", "refit"):
                                primary[mode, condition, seed, step, key] = effects["concept"] - effects["random"]
                            if is_primary and mode == "original":
                                record["foil_layers"] = [{str(layer): data["scores"] for layer, data in p["layers"].items()}
                                                         for p in row["partners"]]
                            packed.write((json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                                          + "\n").encode())
                            count += 1

    expected = json.loads((root / "primary_analysis.json").read_text())["first_letter_practiced"]
    for mode in ("original", "refit"):
        effects = {}
        for (lens, arm, seed, step, key), value in primary.items():
            if lens == mode and arm == "fixed" and step == endpoint:
                effects.setdefault(seed, []).append(value - primary[lens, arm, seed, 0, key]
                                                    - primary[lens, "resampled", seed, endpoint, key]
                                                    + primary[lens, "resampled", seed, 0, key])
        assert all(len(values) == 32 for values in effects.values())
        observed = mean(mean(values) for values in effects.values())
        if abs(observed - expected[f"{mode}/fixed_minus_resampled"]["estimate_logits"]) > 1e-10:
            raise RuntimeError(f"Portable records did not reproduce the {mode} primary estimate")
    return questions, archive.getvalue(), count


@app.function(image=modal.Image.debian_slim(python_version="3.12"), cpu=2, memory=4096, timeout=900,
              volumes={"/study": volume.with_mount_options(read_only=True)})
def collect_portable_records():
    return portable_records(Path("/study/geography-llama31-v1"))


@app.local_entrypoint()
def main(out: str = "results/p3/geography_study_diagnostics.json"):
    summary = summarize_completed.remote()
    path = Path(out)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved diagnostics for {summary['runs']} runs to {path}")


@app.local_entrypoint()
def export_team_records(out: str = "results/p3"):
    questions, archive, count = collect_portable_records.remote()
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "geography_study_questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=2) + "\n")
    (directory / "geography_study_evaluations.jsonl.gz").write_bytes(archive)
    print(f"Exported {len(questions)} exact evaluation questions and {count} observations")
