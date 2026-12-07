# ==========================================================================
# PROVIDED CODE (course case study) - not my original work.
# Role: the flat-plane physics simulation used by the course baseline.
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
Offline simulation: run a creature headless (p.DIRECT), drive its motors, and
record how far it travels (its fitness).

Every pybullet call passes physicsClientId=self.physicsClientId so that each
Simulation owns its own physics server -- required for the multi-processor
ThreadedSim to work.
"""
import pybullet as p
from multiprocessing import Pool


class Simulation:
    def __init__(self, sim_id=0):
        self.physicsClientId = p.connect(p.DIRECT)
        self.sim_id = sim_id

    def run_creature(self, cr, iterations=2400):
        # large, highly-recursive creatures occasionally crash pybullet; wrap
        # the run so one bad creature doesn't kill the whole GA generation
        try:
            pid = self.physicsClientId
            p.resetSimulation(physicsClientId=pid)
            p.setPhysicsEngineParameter(enableFileCaching=0, physicsClientId=pid)
            p.setGravity(0, 0, -10, physicsClientId=pid)

            plane_shape = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=pid)
            floor = p.createMultiBody(plane_shape, plane_shape, physicsClientId=pid)

            # unique filename per sim so parallel sims don't clobber each other
            xml_file = 'temp' + str(self.sim_id) + '.urdf'
            with open(xml_file, 'w') as f:
                f.write(cr.to_xml())
            cid = p.loadURDF(xml_file, physicsClientId=pid)

            # drop the creature from the air
            p.resetBasePositionAndOrientation(cid, [0, 0, 2.5], [0, 0, 0, 1],
                                              physicsClientId=pid)

            for step in range(iterations):
                p.stepSimulation(physicsClientId=pid)
                if step % 24 == 0:   # update motors ~10x/sim-second
                    self.update_motors(cid=cid, cr=cr)
                pos = p.getBasePositionAndOrientation(cid, physicsClientId=pid)[0]
                cr.update_position(pos)
        except Exception:
            print("sim failed, cr links:", len(cr.get_expanded_links()))

    def update_motors(self, cid, cr):
        for jid in range(p.getNumJoints(cid, physicsClientId=self.physicsClientId)):
            m = cr.get_motors()[jid]
            p.setJointMotorControl2(cid, jid,
                                    controlMode=p.VELOCITY_CONTROL,
                                    targetVelocity=m.get_output(),
                                    force=5,
                                    physicsClientId=self.physicsClientId)

    def eval_population(self, pop, iterations):
        """Non-threaded population evaluation: run each creature in turn."""
        for cr in pop.creatures:
            self.run_creature(cr, iterations)


class ThreadedSim:
    """Multi-processor population evaluation using a pool of Simulations.

    NOTE: per the worksheet, pybullet + multiprocessing does not work on
    Windows, M1 Macs and some Intel Macs. On those platforms use
    Simulation.eval_population instead.
    """
    def __init__(self, pool_size):
        self.sims = [Simulation(i) for i in range(pool_size)]

    @staticmethod
    def static_run_creature(sim, cr, iterations):
        sim.run_creature(cr, iterations)
        return cr

    def eval_population(self, pop, iterations):
        pool_args = []
        start_ind = 0
        pool_size = len(self.sims)
        while start_ind < len(pop.creatures):
            this_pool_args = []
            for i in range(start_ind, start_ind + pool_size):
                if i == len(pop.creatures):   # the end
                    break
                sim_ind = i % len(self.sims)
                this_pool_args.append([
                    self.sims[sim_ind],
                    pop.creatures[i],
                    iterations])
            pool_args.append(this_pool_args)
            start_ind = start_ind + pool_size

        new_creatures = []
        for pool_argset in pool_args:
            with Pool(pool_size) as pool:
                # the pool works on copies of the creatures, so receive them back
                creatures = pool.starmap(ThreadedSim.static_run_creature, pool_argset)
                new_creatures.extend(creatures)
        pop.creatures = new_creatures
