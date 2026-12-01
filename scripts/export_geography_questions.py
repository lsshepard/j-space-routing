"""Render the frozen P3 plans as literal prompts with per-run exposure counts."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path

from jsr.p3_followup import FollowupDesign
from jsr.p3_geo import GeographyDesign, geography_item


def question_catalog(plan):
    training, evaluation = {}, {}
    length = plan["checkpoints"][-1] * plan["batch_size"]
    for assignment, manifest in enumerate(plan["manifest"]):
        design_type = FollowupDesign if manifest.get("design_kind") else GeographyDesign
        schedule = design_type.from_manifest(manifest)
        geography = GeographyDesign.from_manifest(manifest)
        for condition in plan["conditions"]:
            items = islice(schedule.training_stream(condition, 0), length)
            group = f"assignment-{assignment}/{condition}"
            counts = Counter((i.entity, i.rule, i.template, i.prefix, i.answer) for i in items)
            for key, count in sorted(counts.items()):
                country, operation, wording, prompt, answer = key
                row = training.setdefault(key, {"country": country, "operation": operation, "wording": wording,
                                                "prompt": prompt, "answer": answer, "presentations": {}})
                row["presentations"][group] = count
        for split, problems in geography.evaluation.items():
            for problem in problems:
                for template in geography.test_templates:
                    item = geography_item(problem, template)
                    key = f"{split}/{problem.country}/{problem.rule}/{template}"
                    row = evaluation.setdefault(key, {"split": split, "country": problem.country, "capital": problem.capital,
                                                      "operation": problem.rule, "wording": template, "prompt": item.prefix,
                                                      "answer": item.answer, "assignments": []})
                    row["assignments"].append(assignment)
    return {"study_id": plan["study_id"], "training_prompts": list(training.values()), "evaluation_prompts": evaluation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    catalog = question_catalog(json.loads(args.plan.read_text()))
    args.out.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
