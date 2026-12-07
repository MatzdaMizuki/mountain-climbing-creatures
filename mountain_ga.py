# ==========================================================================
# MY CODE (Part B project).
# The climbing GA. Adapted from the course ga.py: it reuses the course
# genome, population and creature modules but adds the parameter sweeps,
# encoding modes, logging and the climbing fitness.
# ==========================================================================
"""
Part B -- genetic algorithm for the mountain-climbing task (my own code).

This is the Part B counterpart of the case-study `ga.py`. It reuses the
unchanged genome / creature / population machinery from the course, but:

  * evaluates creatures in the sandbox + mountain arena (MountainSimulation);
  * selects on the fly-proof climbing fitness (creature.get_mountain_fitness);
  * is fully parameterised so a whole experiment matrix (population size,
    mutation rate, genome size, motor strength, encoding mode) can be swept
    from run_experiments.py;
  * returns a per-generation history and can log it to CSV for plotting;
  * guards roulette selection against an all-zero-fitness generation;
  * supports two encoding modes -- "full" (body + motors evolve) and
    "motors_only" (one fixed body, only the motor-control genes evolve).
"""
import copy
import random
import numpy as np

import genome
import population
import creature
from mountain_simulation import MountainSimulation

# Column indices of the three motor-control parameters inside a gene, taken from
# genome.Genome.get_gene_spec(): control-waveform, control-amp, control-freq.
CONTROL_COLS = [14, 15, 16]


def point_mutate_columns(dna, rate, amount, cols):
    """Point-mutate only the given columns of every gene -- used by the
    'motors_only' encoding mode so the body plan is frozen and just the motor
    parameters evolve."""
    new = copy.deepcopy(dna)
    for gene in new:
        for c in cols:
            if np.random.rand() < rate:
                gene[c] = np.clip(gene[c] + np.random.uniform(-amount, amount), 0.0, 0.9999999)
    return new


def _default_config():
    return {
        "label": "baseline",
        "pop_size": 15,
        "gene_count": 3,
        "generations": 12,
        "iterations": 1200,
        "mut_rate": 0.25,
        "mut_amount": 0.25,
        "motor_force": 5,
        "mode": "full",              # "full" | "motors_only"
        "controller": "open",        # "open" | "world_aware"
        "start_xy": (0, -5),         # drop-in at the mountain foot (footprint r=5)
    }


def _breed_full(p1, p2, cfg):
    dna = genome.Genome.crossover(p1.dna, p2.dna)
    dna = genome.Genome.point_mutate(dna, rate=cfg["mut_rate"], amount=cfg["mut_amount"])
    dna = genome.Genome.shrink_mutate(dna, rate=cfg["mut_rate"])
    dna = genome.Genome.grow_mutate(dna, rate=cfg["mut_rate"])
    return dna


def run_ga(cfg=None, seed=0, sim=None, csv_path=None, verbose=True):
    """Run one GA and return a history dict of per-generation statistics.

    If `sim` is given it is reused (the static arena/mountain world is expensive
    to build, so experiments share one simulation); otherwise a fresh one is
    created. If `csv_path` is given the history is written there.
    """
    base = _default_config()
    if cfg:
        base.update(cfg)
    cfg = base
    np.random.seed(seed)
    random.seed(seed)   # genome.crossover uses the stdlib RNG -> seed it too

    own_sim = sim is None
    if own_sim:
        sim = MountainSimulation()
    sim.motor_force = cfg["motor_force"]
    sim.controller_mode = cfg["controller"]

    pop = population.Population(pop_size=cfg["pop_size"], gene_count=cfg["gene_count"])
    if cfg["mode"] == "motors_only":
        # freeze one random body plan across the whole population
        body = creature.Creature(cfg["gene_count"]).dna
        for cr in pop.creatures:
            cr.update_dna(point_mutate_columns(body, 1.0, 0.5, CONTROL_COLS))

    history = {"gen": [], "best": [], "mean": [], "best_height": [],
               "mean_links": [], "max_links": []}
    best_ever_dna, best_ever_fit = None, -1.0

    for gen in range(cfg["generations"]):
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=cfg["iterations"], start_xy=cfg["start_xy"])
        fits = np.array([cr.get_mountain_fitness() for cr in pop.creatures])
        heights = np.array([cr.get_height_climbed() for cr in pop.creatures])
        links = np.array([len(cr.get_expanded_links()) for cr in pop.creatures])

        elite_ind = int(np.argmax(fits))
        if fits[elite_ind] > best_ever_fit:
            best_ever_fit = float(fits[elite_ind])
            best_ever_dna = copy.deepcopy(pop.creatures[elite_ind].dna)

        history["gen"].append(gen)
        history["best"].append(round(float(np.max(fits)), 4))
        history["mean"].append(round(float(np.mean(fits)), 4))
        history["best_height"].append(round(float(heights[elite_ind]), 4))
        history["mean_links"].append(round(float(np.mean(links)), 2))
        history["max_links"].append(int(np.max(links)))
        if verbose:
            print(f"[{cfg['label']}] gen {gen:2d}  best={history['best'][-1]:.3f}"
                  f"  mean={history['mean'][-1]:.3f}"
                  f"  best_height={history['best_height'][-1]:.2f}m"
                  f"  mean_links={history['mean_links'][-1]}")

        # --- selection + reproduction ---
        if fits.sum() <= 0:            # all-zero generation: fall back to uniform
            fit_for_map = np.ones_like(fits)
        else:
            fit_for_map = fits
        fit_map = population.Population.get_fitness_map(list(fit_for_map))

        new_creatures = []
        for _ in range(cfg["pop_size"]):
            p1 = pop.creatures[population.Population.select_parent(fit_map)]
            p2 = pop.creatures[population.Population.select_parent(fit_map)]
            if cfg["mode"] == "motors_only":
                # keep the frozen body: inherit p1's body, mutate only motor genes
                dna = point_mutate_columns(p1.dna, cfg["mut_rate"], cfg["mut_amount"],
                                           CONTROL_COLS)
            else:
                dna = _breed_full(p1, p2, cfg)
            cr = creature.Creature(1)
            cr.update_dna(dna)
            new_creatures.append(cr)

        # elitism: carry the current best genome unchanged into slot 0
        elite = creature.Creature(1)
        elite.update_dna(copy.deepcopy(pop.creatures[elite_ind].dna))
        new_creatures[0] = elite
        pop.creatures = new_creatures

    if best_ever_dna is not None:
        genome.Genome.to_csv(best_ever_dna, "best_" + cfg["label"] + ".csv")
    if csv_path is not None:
        _write_history_csv(history, csv_path, cfg)
    if own_sim:
        import pybullet as p
        p.disconnect(sim.physicsClientId)
    history["best_ever"] = best_ever_fit
    history["best_dna"] = best_ever_dna
    history["config"] = cfg
    return history


def _write_history_csv(history, path, cfg):
    cols = ["gen", "best", "mean", "best_height", "mean_links", "max_links"]
    with open(path, "w") as f:
        f.write("# config: " + str(cfg) + "\n")
        f.write(",".join(cols) + "\n")
        for i in range(len(history["gen"])):
            f.write(",".join(str(history[c][i]) for c in cols) + "\n")


if __name__ == "__main__":
    # quick manual run
    run_ga({"label": "demo", "generations": 6, "pop_size": 10})
