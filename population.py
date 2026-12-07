# ==========================================================================
# PROVIDED CODE (course case study) - not my original work.
# Role: a population of creatures and roulette-wheel parent selection.
# This is part of the "evolving virtual creatures" case study taught in
# the University of London CM3020 AI module (lecturer: Matthew Yee-King).
# It was developed during the course and follows the lecturer's design.
#
# It is included so this project runs on its own. The code I wrote for the
# mountain-climbing task is in: mountain_simulation.py, mountain_ga.py,
# run_experiments.py, plots.py, surrogate.py, surrogate_ga.py,
# make_surrogate_figure.py, cw_mountain_playback.py, and the parts of
# creature.py marked "[MY CODE]". See README.md for the full map.
# ==========================================================================
"""
Population: a collection of creatures to be evaluated (and later, evolved).
"""
import numpy as np
import creature


class Population:
    def __init__(self, pop_size, gene_count):
        self.creatures = [creature.Creature(gene_count=gene_count)
                          for i in range(pop_size)]

    @staticmethod
    def get_fitness_map(fits):
        """Cumulative-sum the fitness values -> the roulette wheel. Each slot's
        width is proportional to that creature's fitness."""
        fitmap = []
        total = 0
        for f in fits:
            total = total + f
            fitmap.append(total)
        return fitmap

    @staticmethod
    def select_parent(fitmap):
        """Spin the roulette wheel: pick a random point in [0, total] and return
        the index of the fitness slot it lands in. Fitter creatures (wider slots)
        are more likely to be chosen."""
        r = np.random.rand() * fitmap[-1]
        for i in range(len(fitmap)):
            if r <= fitmap[i]:
                return i
        return len(fitmap) - 1
