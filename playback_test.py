# ==========================================================================
# PROVIDED CODE (course case study) - not my original work.
# Role: replay an evolved genome from CSV in the pybullet GUI.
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
Load an evolved genome from CSV and watch the creature in the pybullet GUI.

After running ga.py (which saves elite_<gen>.csv files), replay the fittest
creature of any generation:

    python playback_test.py elite_4.csv

Ctrl-C in the terminal to quit.
"""
import os
import sys
import time
import genome
import creature
import pybullet as p


def main(csv_file):
    assert os.path.exists(csv_file), "Tried to load " + csv_file + " but it does not exist"
    dna = genome.Genome.from_csv(csv_file)
    cr = creature.Creature(gene_count=1)
    cr.update_dna(dna)

    p.connect(p.GUI)
    p.setPhysicsEngineParameter(enableFileCaching=0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    plane_shape = p.createCollisionShape(p.GEOM_PLANE)
    floor = p.createMultiBody(plane_shape, plane_shape)
    p.setGravity(0, 0, -10)

    with open('test.urdf', 'w') as f:
        f.write(cr.to_xml())
    rob1 = p.loadURDF('test.urdf')
    p.resetBasePositionAndOrientation(rob1, [0, 0, 2.5], [0, 0, 0, 1])

    motors = cr.get_motors()
    print(f"playing {csv_file}: {p.getNumJoints(rob1)} joints. Ctrl-C to quit.")
    step = 0
    try:
        while True:
            p.stepSimulation()
            if step % 24 == 0:
                for jid in range(p.getNumJoints(rob1)):
                    p.setJointMotorControl2(rob1, jid,
                                            controlMode=p.VELOCITY_CONTROL,
                                            targetVelocity=motors[jid].get_output(),
                                            force=5)
            time.sleep(1.0 / 240)
            step += 1
    except KeyboardInterrupt:
        p.disconnect()


if __name__ == "__main__":
    assert len(sys.argv) == 2, "Usage: python playback_test.py csv_filename"
    main(sys.argv[1])
