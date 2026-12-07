# ==========================================================================
# PROVIDED CODE (course case study) - unit tests that go with the
# case-study modules (genome, creature, population, simulation, ga).
# I wrote them alongside that course code; they are not part of my
# Part B contribution. Run all of them with:
#     python -m unittest test_genome test_creature test_population test_simulation test_ga
# ==========================================================================
import unittest
import population


class TestPop(unittest.TestCase):
    def testPopExists(self):
        pop = population.Population(pop_size=10, gene_count=4)
        self.assertIsNotNone(pop)

    def testPopHasIndis(self):
        pop = population.Population(pop_size=10, gene_count=4)
        self.assertEqual(len(pop.creatures), 10)

    # --- lab 42140: roulette-wheel selection ---
    def testFitmap(self):
        fits = [2.5, 1.2, 3.4]
        want = [2.5, 3.7, 7.1]
        fitmap = population.Population.get_fitness_map(fits)
        self.assertEqual(fitmap, want)

    def testSelPar(self):
        fits = [2.5, 1.2, 3.4]
        fitmap = population.Population.get_fitness_map(fits)
        pid = population.Population.select_parent(fitmap)
        self.assertLess(pid, 3)

    def testSelPar2(self):
        # 2nd fitness (1000) dwarfs the others, so index 1 should be chosen
        fits = [0, 1000, 0.1]
        fitmap = population.Population.get_fitness_map(fits)
        pid = population.Population.select_parent(fitmap)
        self.assertEqual(pid, 1)


if __name__ == "__main__":
    unittest.main()
