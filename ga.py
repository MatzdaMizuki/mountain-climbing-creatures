# ==========================================================================
# PROVIDED CODE (course case study) - not my original work.
# Role: the course baseline GA loop (evolve creatures to travel further on flat ground).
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
The full genetic algorithm: evolve a population of creatures to move further.

Each generation:
  1. evaluate every creature (fitness = distance travelled)
  2. print stats
  3. roulette-wheel select two parents per offspring
  4. crossover + point/shrink/grow mutation -> new genome -> new creature
  5. elitism: carry the fittest creature into the next generation (and save its
     genome to elite_<gen>.csv so you can replay it in the GUI later)

Usage (with venv active):
    python ga.py                       # pop 20, 3 genes, 5 generations
    python ga.py 30 3 10               # pop 30, 3 genes, 10 generations
    python ga.py 30 3 10 2400          # ... 2400 frames per evaluation
"""
import sys
import numpy as np
import genome
import population
import simulation
import creature


def main(pop_size=20, gene_count=3, generations=5, iterations=2400):
    pop = population.Population(pop_size=pop_size, gene_count=gene_count)
    sim = simulation.Simulation()

    for generation in range(generations):
        sim.eval_population(pop, iterations)

        fits = [cr.get_distance_travelled() for cr in pop.creatures]
        links = [len(cr.get_expanded_links()) for cr in pop.creatures]
        print(generation,
              "fittest:", np.round(np.max(fits), 3),
              "mean:", np.round(np.mean(fits), 3),
              "mean links:", np.round(np.mean(links), 1),
              "max links:", int(np.max(links)))

        fit_map = population.Population.get_fitness_map(fits)
        new_creatures = []
        for i in range(len(pop.creatures)):
            p1_ind = population.Population.select_parent(fit_map)
            p2_ind = population.Population.select_parent(fit_map)
            p1 = pop.creatures[p1_ind]
            p2 = pop.creatures[p2_ind]
            dna = genome.Genome.crossover(p1.dna, p2.dna)
            dna = genome.Genome.point_mutate(dna, rate=0.25, amount=0.25)
            dna = genome.Genome.shrink_mutate(dna, rate=0.25)
            dna = genome.Genome.grow_mutate(dna, rate=0.25)
            cr = creature.Creature(1)
            cr.update_dna(dna)
            new_creatures.append(cr)

        # elitism: keep the fittest creature (reset, via a fresh creature)
        max_fit = np.max(fits)
        for cr in pop.creatures:
            if cr.get_distance_travelled() == max_fit:
                elite = creature.Creature(1)
                elite.update_dna(cr.dna)
                new_creatures[0] = elite
                genome.Genome.to_csv(cr.dna, "elite_" + str(generation) + ".csv")
                break

        pop.creatures = new_creatures


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*args)
