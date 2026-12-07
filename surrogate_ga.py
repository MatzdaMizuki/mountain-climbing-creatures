# ==========================================================================
# MY CODE (Part B project).
# The GA that uses the surrogate to screen offspring before simulating.
# ==========================================================================
"""
Part B (exceptional) -- surrogate-assisted GA ("evolving in imagination").

Same climbing GA as mountain_ga, with one change: when producing each new
generation it breeds OVERSAMPLE x P candidate offspring, predicts their fitness
with the learned surrogate world model (surrogate.py), and keeps only the top P
to actually simulate. The number of expensive pybullet evaluations per
generation is unchanged (P), so baseline and surrogate runs are compared at an
exactly equal physics budget -- the only question is whether spending that budget
on model-screened creatures climbs higher.
"""
import copy
import random
import numpy as np

import genome
import population
import creature
from mountain_simulation import MountainSimulation
from mountain_ga import _default_config, _breed_full
from surrogate import Surrogate


def run_surrogate_ga(cfg=None, seed=0, sim=None, use_surrogate=True, oversample=4,
                     verbose=False):
    base = _default_config()
    if cfg:
        base.update(cfg)
    cfg = base
    np.random.seed(seed)
    random.seed(seed)

    own_sim = sim is None
    if own_sim:
        sim = MountainSimulation()
    sim.motor_force = cfg["motor_force"]
    sim.controller_mode = cfg["controller"]
    P = cfg["pop_size"]

    pop = population.Population(pop_size=P, gene_count=cfg["gene_count"])
    surr = Surrogate(min_train=P, seed=seed)

    history = {"gen": [], "best": [], "mean": [], "best_height": [], "surr_acc": []}

    for gen in range(cfg["generations"]):
        # --- P real physics evaluations of the current population ---
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=cfg["iterations"], start_xy=cfg["start_xy"])
        fits = np.array([cr.get_mountain_fitness() for cr in pop.creatures])
        heights = np.array([cr.get_height_climbed() for cr in pop.creatures])

        # held-out surrogate accuracy: how well last gen's model ranked this
        # (freshly evaluated, not-yet-trained-on) population
        acc = surr.rank_accuracy(pop.creatures, fits)
        for cr, f in zip(pop.creatures, fits):
            surr.add(cr, f)
        surr.fit()

        elite_ind = int(np.argmax(fits))
        history["gen"].append(gen)
        history["best"].append(round(float(np.max(fits)), 4))
        history["mean"].append(round(float(np.mean(fits)), 4))
        history["best_height"].append(round(float(heights[elite_ind]), 4))
        history["surr_acc"].append(round(acc, 4) if acc == acc else None)
        if verbose:
            tag = "surr" if use_surrogate else "base"
            print(f"[{tag}] gen {gen:2d} best={history['best'][-1]:.3f} "
                  f"height={history['best_height'][-1]:.2f} acc={history['surr_acc'][-1]}")

        # --- selection ---
        fit_for_map = np.ones_like(fits) if fits.sum() <= 0 else fits
        fit_map = population.Population.get_fitness_map(list(fit_for_map))

        def breed_one():
            p1 = pop.creatures[population.Population.select_parent(fit_map)]
            p2 = pop.creatures[population.Population.select_parent(fit_map)]
            c = creature.Creature(1)
            c.update_dna(_breed_full(p1, p2, cfg))
            return c

        if use_surrogate and surr.model is not None:
            # imagine OVERSAMPLE x P offspring, keep the top P by predicted fitness
            candidates = [breed_one() for _ in range(oversample * P)]
            pred = surr.predict(candidates)
            keep = np.argsort(pred)[-P:]
            new_creatures = [candidates[i] for i in keep]
        else:
            new_creatures = [breed_one() for _ in range(P)]

        elite = creature.Creature(1)
        elite.update_dna(copy.deepcopy(pop.creatures[elite_ind].dna))
        new_creatures[0] = elite
        pop.creatures = new_creatures

    if own_sim:
        import pybullet as p
        p.disconnect(sim.physicsClientId)
    history["best_ever"] = max(history["best"])
    return history


if __name__ == "__main__":
    h = run_surrogate_ga({"generations": 8, "pop_size": 20}, seed=0, verbose=True)
    print("best_ever", h["best_ever"])
