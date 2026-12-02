"""Recompute the published comparisons from frozen CSVs (Python standard library)."""
import argparse
import csv
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "docs/assets/results"
METHODS = {"beyond_mimic": "BeyondMimic (MjLab)", "static_search": "Static Search",
           "mimicx": "MimicX", "sonic": "Released SONIC"}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def motion_table(rows):
    table = {}
    totals = {method: [0, 0] for method in METHODS}
    for row in rows:
        key = row["task_id"], row["condition"], row["method"]
        method = key[-1]
        count, complete = int(row["count"]), int(row["complete"])
        if key in table or method not in METHODS:
            raise ValueError(f"Duplicate or unknown study cell: {key}")
        if count != (3 if method == "sonic" else 6) or not 0 <= complete <= count:
            raise ValueError(f"Invalid denominator or completion: {key}")
        table[key] = row
        totals[method][0] += complete
        totals[method][1] += count
    tasks = {k[0] for k in table}
    if len(tasks) != 12 or set(table) != set(product(tasks, ("nominal", "perturbed"), METHODS)):
        raise ValueError("Incomplete 12-motion x condition x method matrix")
    return table, totals


def report(root):
    table, totals = motion_table(read(root / "motion-study/all_tasks.csv"))
    for key, (done, count) in totals.items():
        yield f"{METHODS[key]}: {done}/{count} full-motion executions"
    for task in ("bones_broad_jump", "bones_heel_toe"):
        control, ours = [table[task, "nominal", m] for m in ("static_search", "mimicx")]
        if any(r["count"] != r["complete"] for r in (control, ours)):
            raise ValueError(f"Expected matched complete nominal evaluations: {task}")
        a, b = [float(r["full_horizon_world_mean_cm"]) for r in (control, ours)]
        yield f"{ours['label']}: {a:.2f} vs {b:.2f} cm, {100*(1-b/a):.2f}% lower (nominal world mean; Static Search vs MimicX)"
    scenes = read(root / "collision_scene_results.csv")
    if {r['case'] for r in scenes} != {'forest', 'track', 'bench', 'stairs', 'parkour'} or len(scenes) != 5:
        raise ValueError("Expected five distinct paired collision scenes")
    for field in ("fixed_completion", "refined_completion"):
        counts = [int(r[field]) for r in scenes]
        if not all(0 <= n <= 3 for n in counts):
            raise ValueError("Invalid paired scene completion count")
        yield f"{field}: {sum(counts)}/15 across five scenes"
    for r in read(root / "motion-study/broad-jump-selection.csv"):
        yield (f"Broad Jump slot {r['slot']} at {r['update']} updates: {r['reason']}; "
               f"training parent {r['training_parent']}, retained {r['retained']}")
    for r in read(root / "accept_protect_decisions.csv"):
        yield f"{r['task']} seed {r['train_seed']}: {r['outcome']} ({r['selected_policy']})"
    gate = read(root / "reward_higher_regression_rejection.csv")
    parent, = [r for r in gate if r["decision"] == "kept"]
    for r in gate:
        if r is parent:
            continue
        lost = int(parent["worst_frontier"]) - int(r["worst_frontier"])
        yield (f"{r['policy']}: recorded {r['decision']}; reward {parent['reward']} to {r['reward']}, "
               f"worst frontier {parent['worst_frontier']} to {r['worst_frontier']} ({lost} steps lost)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    print("\n".join(report(parser.parse_args().results)))
