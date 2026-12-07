# ==========================================================================
# PROVIDED CODE (course case study) - unit tests that go with the
# case-study modules (genome, creature, population, simulation, ga).
# I wrote them alongside that course code; they are not part of my
# Part B contribution. Run all of them with:
#     python -m unittest test_genome test_creature test_population test_simulation test_ga
# ==========================================================================
import unittest
import sys
import simulation
import creature
import population


class TestSim(unittest.TestCase):
    def testSimExists(self):
        sim = simulation.Simulation()
        self.assertIsNotNone(sim)

    def testSimId(self):
        sim = simulation.Simulation()
        self.assertIsNotNone(sim.physicsClientId)

    def testRun(self):
        sim = simulation.Simulation()
        self.assertIsNotNone(sim.run_creature)

    def testPos(self):
        sim = simulation.Simulation()
        cr = creature.Creature(gene_count=3)
        sim.run_creature(cr)
        self.assertNotEqual(cr.start_position, cr.last_position)

    def testProcNoThread(self):
        # single-process population evaluation (works on every platform)
        pop = population.Population(pop_size=20, gene_count=3)
        sim = simulation.Simulation()
        sim.eval_population(pop, 2400)
        dists = [cr.get_distance_travelled() for cr in pop.creatures]
        print(dists)
        self.assertIsNotNone(dists)

    @unittest.skipIf(sys.platform == "darwin",
                     "pybullet + multiprocessing hangs on M1/Intel macOS (per worksheet)")
    def testProc(self):
        pop = population.Population(pop_size=20, gene_count=3)
        tsim = simulation.ThreadedSim(pool_size=8)
        tsim.eval_population(pop, 2400)
        dists = [cr.get_distance_travelled() for cr in pop.creatures]
        print(dists)
        self.assertIsNotNone(dists)


if __name__ == "__main__":
    unittest.main()
