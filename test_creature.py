# ==========================================================================
# PROVIDED CODE (course case study) - unit tests that go with the
# case-study modules (genome, creature, population, simulation, ga).
# I wrote them alongside that course code; they are not part of my
# Part B contribution. Run all of them with:
#     python -m unittest test_genome test_creature test_population test_simulation test_ga
# ==========================================================================
import unittest
import creature
import pybullet as p


class TestCreature(unittest.TestCase):
    def testCreatExists(self):
        self.assertIsNotNone(creature.Creature)

    def testCreatureGetFlatLinks(self):
        c = creature.Creature(gene_count=4)
        links = c.get_flat_links()
        self.assertEqual(len(links), 4)

    def testExpLinks(self):
        c = creature.Creature(gene_count=25)
        links = c.get_flat_links()
        exp_links = c.get_expanded_links()
        self.assertGreaterEqual(len(exp_links), len(links))

    def testToXML(self):
        c = creature.Creature(gene_count=3)
        xml_str = c.to_xml()
        self.assertIn("<robot", xml_str)

    # --- lab 32220: motors ---
    def testMotor(self):
        m = creature.Motor(0.1, 0.5, 0.5)
        self.assertIsNotNone(m)

    def testMotorVal(self):
        m = creature.Motor(0.1, 0.5, 0.5)
        self.assertEqual(m.get_output(), 1)

    def testMotorVal2(self):
        m = creature.Motor(0.6, 0.5, 0.5)
        m.get_output()
        m.get_output()
        self.assertGreater(m.get_output(), 0)

    def testGetMotors(self):
        c = creature.Creature(gene_count=4)
        c.get_expanded_links()
        motors = c.get_motors()
        # one motor per joint (every expanded link except the root)
        self.assertEqual(len(motors), len(c.exp_links) - 1)

    # --- lab 41110: distance / fitness ---
    def testDist(self):
        c = creature.Creature(3)
        c.update_position((0, 0, 0))
        d1 = c.get_distance_travelled()
        c.update_position((1, 1, 1))
        d2 = c.get_distance_travelled()
        self.assertGreater(d2, d1)

    def testLoadXML(self):
        c = creature.Creature(gene_count=2)
        xml_str = c.to_xml()
        with open('test.urdf', 'w') as f:
            f.write(xml_str)
        p.connect(p.DIRECT)
        cid = p.loadURDF('test.urdf')
        self.assertIsNotNone(cid)
        p.disconnect()


if __name__ == "__main__":
    unittest.main()
