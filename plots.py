# ==========================================================================
# MY CODE (Part B project).
# Draws the result figures from results/results.json.
# ==========================================================================
"""
Part B -- plotting (my own code).

Reads results/results.json (written by run_experiments.py) and produces the
figures used in the report, into results/figures/.
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")


def load():
    with open(os.path.join(RESULTS_DIR, "results.json")) as f:
        return json.load(f)


def curve(ax, r, metric, label):
    g = r["gen"]
    m = r[metric + "_mean"]
    s = r[metric + "_std"]
    lo = [a - b for a, b in zip(m, s)]
    hi = [a + b for a, b in zip(m, s)]
    ax.plot(g, m, marker="o", ms=3, label=label)
    ax.fill_between(g, lo, hi, alpha=0.15)


def group_fig(data, labels, title, fname, metric="best", ylabel="best climbing fitness (m progress)"):
    fig, ax = plt.subplots(figsize=(6, 4))
    for lab, disp in labels:
        if lab in data:
            curve(ax, data[lab], metric, disp)
    ax.set_xlabel("generation")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=130)
    plt.close(fig)
    print("wrote", fname)


def bar_final(data, labels, title, fname, metric="best_height"):
    fig, ax = plt.subplots(figsize=(6, 4))
    xs, ys, es = [], [], []
    for lab, disp in labels:
        if lab in data:
            xs.append(disp)
            ys.append(data[lab][metric + "_mean"][-1])
            es.append(data[lab][metric + "_std"][-1])
    ax.bar(xs, ys, yerr=es, capsize=4, color="#4c72b0")
    ax.set_ylabel("final height climbed (m)")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=130)
    plt.close(fig)
    print("wrote", fname)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    d = load()

    group_fig(d, [("pop10", "pop 10"), ("pop20", "pop 20"), ("pop30", "pop 30")],
              "Effect of population size", "fig_popsize.png")
    group_fig(d, [("mut0.10", "rate 0.10"), ("mut0.25", "rate 0.25"), ("mut0.40", "rate 0.40")],
              "Effect of mutation rate", "fig_mutation.png")
    group_fig(d, [("genes2", "2 genes"), ("genes3", "3 genes"), ("genes5", "5 genes")],
              "Effect of initial genome size", "fig_genome.png")
    group_fig(d, [("open", "open-loop"), ("world_aware", "world-aware")],
              "Encoding: open-loop vs world-aware controller", "fig_controller.png")
    group_fig(d, [("force2", "force 2"), ("force5", "force 5"), ("force10", "force 10")],
              "Encoding: motor strength", "fig_motor.png")

    # height-climbed summary bars for the two advanced experiments
    bar_final(d, [("open", "open-loop"), ("world_aware", "world-aware")],
              "Final height climbed by controller type", "fig_controller_height.png")
    bar_final(d, [("force2", "force 2"), ("force5", "force 5"), ("force10", "force 10")],
              "Final height climbed by motor strength", "fig_motor_height.png")


if __name__ == "__main__":
    main()
