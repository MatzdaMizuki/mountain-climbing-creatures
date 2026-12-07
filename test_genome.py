# ==========================================================================
# PROVIDED CODE (course case study) - unit tests that go with the
# case-study modules (genome, creature, population, simulation, ga).
# I wrote them alongside that course code; they are not part of my
# Part B contribution. Run all of them with:
#     python -m unittest test_genome test_creature test_population test_simulation test_ga
# ==========================================================================
import unittest
import os
import genome
import numpy as np


class GenomeTest(unittest.TestCase):
    # --- worksheet tests ---
    def testClassExists(self):
        self.assertIsNotNone(genome.Genome)

    def testRandomGene(self):
        self.assertIsNotNone(genome.Genome.get_random_gene)

    def testRandomGeneNotNone(self):
        self.assertIsNotNone(genome.Genome.get_random_gene(5))

    def testRandomGeneHasValues(self):
        gene = genome.Genome.get_random_gene(5)
        self.assertIsNotNone(gene[0])

    def testRandomGeneLength(self):
        gene = genome.Genome.get_random_gene(20)
        self.assertEqual(len(gene), 20)

    def testRandGeneIsNumpyArrays(self):
        gene = genome.Genome.get_random_gene(20)
        self.assertEqual(type(gene), np.ndarray)

    def testRandomGenomeExists(self):
        data = genome.Genome.get_random_genome(20, 5)
        self.assertIsNotNone(data)

    def testGeneSpecScale(self):
        spec = genome.Genome.get_gene_spec()
        gene = genome.Genome.get_random_gene(20)
        self.assertGreater(gene[spec["link-length"]["ind"]], 0)

    def testGeneToGeneDict(self):
        spec = genome.Genome.get_gene_spec()
        gene = genome.Genome.get_random_gene(len(spec))
        gene_dict = genome.Genome.get_gene_dict(gene, spec)
        self.assertIn("link-recurrence", gene_dict)

    def testGenomeToDict(self):
        spec = genome.Genome.get_gene_spec()
        dna = genome.Genome.get_random_genome(len(spec), 3)
        genome_dicts = genome.Genome.get_genome_dicts(dna, spec)
        self.assertEqual(len(genome_dicts), 3)

    # --- extra tests (the worksheet invites these) ---
    def testGeneValuesInRange(self):
        # genes are numbers in the range 0-1
        gene = genome.Genome.get_random_gene(100)
        self.assertTrue(np.all(gene >= 0) and np.all(gene <= 1))

    def testGeneIsRandom(self):
        # two genes should not be identical (a real randomness check)
        g1 = genome.Genome.get_random_gene(50)
        g2 = genome.Genome.get_random_gene(50)
        self.assertFalse(np.array_equal(g1, g2))

    def testGenomeGeneCount(self):
        # get_random_genome(length, count) -> `count` genes each `length` long
        dna = genome.Genome.get_random_genome(20, 5)
        self.assertEqual(len(dna), 5)
        self.assertEqual(len(dna[0]), 20)

    def testGeneDictScaling(self):
        # a value with scale s should be raw_value * s
        spec = genome.Genome.get_gene_spec()
        gene = genome.Genome.get_random_gene(len(spec))
        gene_dict = genome.Genome.get_gene_dict(gene, spec)
        ind = spec["joint-origin-rpy-1"]["ind"]
        expected = gene[ind] * (np.pi * 2)
        self.assertAlmostEqual(gene_dict["joint-origin-rpy-1"], expected)

    # --- lab 32100: graph expansion (URDFLink + expandLinks) ---
    def testFlatLinks(self):
        links = [
            genome.URDFLink(name="A", parent_name=None, recur=1),
            genome.URDFLink(name="B", parent_name="A", recur=1),
            genome.URDFLink(name="C", parent_name="B", recur=2),
            genome.URDFLink(name="D", parent_name="C", recur=1),
        ]
        self.assertIsNotNone(links)

    def testExpandLinks1(self):
        links = [
            genome.URDFLink(name="A", parent_name="None", recur=1),
            genome.URDFLink(name="B", parent_name="A", recur=2),
        ]
        exp_links = [links[0]]
        genome.Genome.expandLinks(links[0], links[0].name, links, exp_links)
        self.assertEqual(len(exp_links), 3)

    def testExpandLinks2(self):
        links = [
            genome.URDFLink(name="A", parent_name="None", recur=1),
            genome.URDFLink(name="B", parent_name="A", recur=1),
            genome.URDFLink(name="C", parent_name="B", recur=2),
            genome.URDFLink(name="D", parent_name="C", recur=1),
        ]
        exp_links = [links[0]]
        genome.Genome.expandLinks(links[0], links[0].name, links, exp_links)
        self.assertEqual(len(exp_links), 6)

    # --- lab 32170: genome -> flat links ---
    def testGetLinks(self):
        spec = genome.Genome.get_gene_spec()
        dna = genome.Genome.get_random_genome(len(spec), 3)
        gdicts = genome.Genome.get_genome_dicts(dna, spec)
        links = genome.Genome.genome_to_links(gdicts)
        self.assertEqual(len(links), 3)

    def testGetLinksUniqueNames(self):
        spec = genome.Genome.get_gene_spec()
        dna = genome.Genome.get_random_genome(len(spec), 3)
        gdicts = genome.Genome.get_genome_dicts(dna, spec)
        links = genome.Genome.genome_to_links(gdicts)
        for l in links:
            names = [link.name for link in links if link.name == l.name]
            self.assertEqual(len(names), 1)

    def testExpandedNamesAreUnique(self):
        # the whole point of the final version: no duplicate link names
        links = [
            genome.URDFLink(name="A", parent_name="None", recur=1),
            genome.URDFLink(name="B", parent_name="A", recur=1),
            genome.URDFLink(name="C", parent_name="B", recur=2),
            genome.URDFLink(name="D", parent_name="C", recur=1),
        ]
        exp_links = [links[0]]
        genome.Genome.expandLinks(links[0], links[0].name, links, exp_links)
        names = [l.name for l in exp_links]
        self.assertEqual(len(names), len(set(names)))


    # --- lab 42140: genetic operators ---
    def testCrossover(self):
        g1 = [[1], [2], [3]]
        g2 = [[4], [5], [6]]
        for i in range(10):
            g3 = genome.Genome.crossover(g1, g2)
            self.assertGreater(len(g3), 0)

    def test_point(self):
        g1 = np.array([[1.0], [2.0], [3.0]])
        g2 = genome.Genome.point_mutate(g1, rate=1, amount=0.25)
        self.assertFalse(np.array_equal(g1, g2))

    def test_point_range(self):
        g1 = np.array([[1.0], [0.0], [1.0], [0.0]])
        for i in range(100):
            g2 = genome.Genome.point_mutate(g1, rate=1, amount=0.25)
            self.assertLess(np.max(g2), 1.0)
            self.assertGreaterEqual(np.min(g2), 0.0)

    def test_shrink(self):
        g1 = np.array([[1.0], [2.0]])
        g2 = genome.Genome.shrink_mutate(g1, rate=1.0)
        self.assertEqual(len(g2), 1)

    def test_shrink2(self):
        g1 = np.array([[1.0], [2.0]])
        g2 = genome.Genome.shrink_mutate(g1, rate=0.0)
        self.assertEqual(len(g2), 2)

    def test_shrink3(self):
        g1 = np.array([[1.0]])
        g2 = genome.Genome.shrink_mutate(g1, rate=1.0)
        self.assertEqual(len(g2), 1)

    def test_grow1(self):
        g1 = np.array([[1.0], [2.0]])
        g2 = genome.Genome.grow_mutate(g1, rate=1)
        self.assertGreater(len(g2), len(g1))

    def test_grow2(self):
        g1 = np.array([[1.0], [2.0]])
        g2 = genome.Genome.grow_mutate(g1, rate=0)
        self.assertEqual(len(g2), len(g1))

    def test_tocsv(self):
        g1 = [[1, 2, 3]]
        genome.Genome.to_csv(g1, 'test.csv')
        self.assertTrue(os.path.exists('test.csv'))

    def test_tocsv_content(self):
        g1 = [[1, 2, 3]]
        genome.Genome.to_csv(g1, 'test.csv')
        expect = "1,2,3,\n"
        with open('test.csv') as f:
            self.assertEqual(f.read(), expect)

    def test_tocsv_content2(self):
        g1 = [[1, 2, 3], [4, 5, 6]]
        genome.Genome.to_csv(g1, 'test.csv')
        expect = "1,2,3,\n4,5,6,\n"
        with open('test.csv') as f:
            self.assertEqual(f.read(), expect)

    def test_from_csv(self):
        g1 = [[1, 2, 3]]
        genome.Genome.to_csv(g1, 'test.csv')
        g2 = genome.Genome.from_csv('test.csv')
        self.assertTrue(np.array_equal(g1, g2))

    def test_from_csv2(self):
        g1 = [[1, 2, 3], [4, 5, 6]]
        genome.Genome.to_csv(g1, 'test.csv')
        g2 = genome.Genome.from_csv('test.csv')
        self.assertTrue(np.array_equal(g1, g2))


if __name__ == "__main__":
    unittest.main()
