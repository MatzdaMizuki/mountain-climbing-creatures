# ==========================================================================
# PROVIDED CODE (course case study) - unit tests that go with the
# case-study modules (genome, creature, population, simulation, ga).
# I wrote them alongside that course code; they are not part of my
# Part B contribution. Run all of them with:
#     python -m unittest test_genome test_creature test_population test_simulation test_ga
# ==========================================================================
import unittest
import population
import simulation


class TestGA(unittest.TestCase):
    def testBasicGA(self):
        pop = population.Population(pop_size=10, gene_count=3)
        sim = simulation.Simulation()
        sim.eval_population(pop, 2400)
        fits = [cr.get_distance_travelled() for cr in pop.creatures]
        fit_map = population.Population.get_fitness_map(fits)
        # selection: pick two parents for each new individual
        for i in range(len(pop.creatures)):
            p1_ind = population.Population.select_parent(fit_map)
            p2_ind = population.Population.select_parent(fit_map)
            p1 = pop.creatures[p1_ind]
            p2 = pop.creatures[p2_ind]
            self.assertIsNotNone(p1)
            self.assertIsNotNone(p2)


if __name__ == "__main__":
    unittest.main()
