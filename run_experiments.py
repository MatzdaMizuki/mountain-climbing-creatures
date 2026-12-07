# ==========================================================================
# MY CODE (Part B project).
# Runs the whole experiment matrix (population, mutation, genome size,
# motor force, controller) with 4 seeds each and writes results/.
# ==========================================================================
"""
Part B -- experiment driver.

Runs the full experiment matrix for the report, repeating every configuration
over several random seeds, and writes:
  * results/<label>_agg.csv   -- per-generation mean/std across seeds
  * results/summary.csv       -- one row per configuration (final performance)
  * results/results.json      -- everything, for plots.py
  * champion_<label>.csv       -- best evolved genome per config (for the video)

A single MountainSimulation is shared across every run: the arena + mountain
world is static and expensive to build, so we build it once and just retune the
per-run knobs (motor strength, controller mode) each time.
"""
import json
import os
import numpy as np
import pybullet as p

import genome
from mountain_simulation import MountainSimulation
from mountain_ga import run_ga

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

SEEDS = [0, 1, 2, 3]
COMMON = {"pop_size": 20, "gene_count": 3, "generations": 15,
          "iterations": 1200, "mut_rate": 0.25, "motor_force": 5,
          "controller": "open", "mode": "full", "start_xy": (0, -5)}

# (group, label, overrides). Groups organise the plots in the report.
CONFIGS = [
    ("popsize",    "pop10",       {"pop_size": 10}),
    ("popsize",    "pop20",       {"pop_size": 20}),
    ("popsize",    "pop30",       {"pop_size": 30}),
    ("mutation",   "mut0.10",     {"mut_rate": 0.10}),
    ("mutation",   "mut0.25",     {"mut_rate": 0.25}),
    ("mutation",   "mut0.40",     {"mut_rate": 0.40}),
    ("genome",     "genes2",      {"gene_count": 2}),
    ("genome",     "genes3",      {"gene_count": 3}),
    ("genome",     "genes5",      {"gene_count": 5}),
    ("controller", "open",        {"controller": "open"}),
    ("controller", "world_aware", {"controller": "world_aware"}),
    ("motor",      "force2",      {"motor_force": 2}),
    ("motor",      "force5",      {"motor_force": 5}),
    ("motor",      "force10",     {"motor_force": 10}),
]


def aggregate(histories):
    """Stack per-seed histories -> per-generation mean/std arrays."""
    keys = ["best", "mean", "best_height", "mean_links"]
    out = {"gen": histories[0]["gen"]}
    for k in keys:
        arr = np.array([h[k] for h in histories])   # (seeds, gens)
        out[k + "_mean"] = arr.mean(axis=0).round(4).tolist()
        out[k + "_std"] = arr.std(axis=0).round(4).tolist()
    return out


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sim = MountainSimulation()
    all_results = {}
    summary_rows = []

    for group, label, overrides in CONFIGS:
        cfg = dict(COMMON)
        cfg.update(overrides)
        cfg["label"] = label
        histories = []
        best_fit, best_dna = -1.0, None
        for seed in SEEDS:
            h = run_ga(cfg, seed=seed, sim=sim, verbose=False)
            histories.append(h)
            if h["best_ever"] > best_fit:
                best_fit, best_dna = h["best_ever"], h["best_dna"]
        agg = aggregate(histories)
        agg["group"], agg["label"], agg["config"] = group, label, cfg
        all_results[label] = agg

        # per-config aggregated CSV
        with open(os.path.join(RESULTS_DIR, label + "_agg.csv"), "w") as f:
            f.write("gen,best_mean,best_std,height_mean,height_std,mean_mean\n")
            for i in range(len(agg["gen"])):
                f.write(f"{agg['gen'][i]},{agg['best_mean'][i]},{agg['best_std'][i]},"
                        f"{agg['best_height_mean'][i]},{agg['best_height_std'][i]},"
                        f"{agg['mean_mean'][i]}\n")

        # champion genome for this config (best over all seeds)
        if best_dna is not None:
            genome.Genome.to_csv(best_dna, "champion_" + label + ".csv")

        final_best = agg["best_mean"][-1]
        final_height = agg["best_height_mean"][-1]
        summary_rows.append((group, label, round(final_best, 3),
                             round(agg["best_std"][-1], 3),
                             round(final_height, 3), round(best_fit, 3)))
        print(f"done {group:10s} {label:12s} final_best={final_best:.3f}"
              f"  final_height={final_height:.2f}m  champ={best_fit:.3f}")

    with open(os.path.join(RESULTS_DIR, "summary.csv"), "w") as f:
        f.write("group,label,final_best_mean,final_best_std,final_height_m,champion_best\n")
        for r in summary_rows:
            f.write(",".join(str(x) for x in r) + "\n")
    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump(all_results, f, indent=1, default=lambda o: getattr(o, "tolist", lambda: str(o))())

    p.disconnect(sim.physicsClientId)
    print("\nALL EXPERIMENTS DONE ->", RESULTS_DIR)


if __name__ == "__main__":
    main()
