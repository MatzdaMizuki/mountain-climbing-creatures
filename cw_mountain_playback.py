# ==========================================================================
# MY CODE (Part B project).
# GUI replay of a champion genome on the mountain. The arena set-up is
# adapted from the course environment file (cw-envt.py); the replay is mine.
# ==========================================================================
"""
Part B -- GUI playback for the video (my own code).

Loads the sandbox + mountain arena in the pybullet GUI and replays an evolved
champion genome so you can watch (and screen-record) a creature climb.

Usage (venv active):
    python cw_mountain_playback.py champion_pop30.csv
    python cw_mountain_playback.py champion_world_aware.csv world_aware
The optional 2nd argument sets the controller mode ("open" or "world_aware")
and must match how the champion was evolved.
"""
import os
import sys
import time
import pybullet as p

import genome
import creature
import mountain_simulation as ms

HERE = os.path.dirname(os.path.abspath(__file__))


def build_world(pid):
    """Same arena + mountain as MountainSimulation, but in the GUI client."""
    p.setGravity(0, 0, -10, physicsClientId=pid)
    sim = ms.MountainSimulation.__new__(ms.MountainSimulation)  # borrow the builders
    sim.physicsClientId = pid
    sim._make_arena()
    p.setAdditionalSearchPath(ms.SHAPES_DIR, physicsClientId=pid)
    p.loadURDF("gaussian_pyramid.urdf", [0, 0, ms.MOUNTAIN_Z],
               p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=1, physicsClientId=pid)
    return sim


def main(csv_file, controller="open", start_xy=(0, -5), iterations=2400):
    pid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=pid)
    p.resetDebugVisualizerCamera(cameraDistance=9, cameraYaw=50, cameraPitch=-35,
                                 cameraTargetPosition=[0, -2, 1], physicsClientId=pid)
    sim = build_world(pid)
    sim.motor_force = 5
    sim.controller_mode = controller

    dna = genome.Genome.from_csv(csv_file)
    cr = creature.Creature(1)
    cr.update_dna(dna)
    with open(os.path.join(HERE, "playback.urdf"), "w") as f:
        f.write(cr.to_xml())
    cid = p.loadURDF(os.path.join(HERE, "playback.urdf"), physicsClientId=pid)
    sim.creature_id = cid
    p.resetBasePositionAndOrientation(cid, [start_xy[0], start_xy[1], 2.5],
                                      [0, 0, 0, 1], physicsClientId=pid)

    sim._ctrl_dir, sim._ctrl_tick, sim._ctrl_window_d = 1.0, 0, None
    p.setRealTimeSimulation(0, physicsClientId=pid)
    for step in range(iterations):
        p.stepSimulation(physicsClientId=pid)
        pos = p.getBasePositionAndOrientation(cid, physicsClientId=pid)[0]
        cr.update_climb(pos)
        if step % 24 == 0:
            sim.update_motors(cid, cr, pos)
        time.sleep(1.0 / 240.0)
    print(f"height climbed: {cr.get_height_climbed():.2f} m   "
          f"progress: {cr.get_mountain_fitness():.2f} m")
    input("press Enter to quit...")


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "champion_pop30.csv"
    mode = sys.argv[2] if len(sys.argv) > 2 else "open"
    main(csv, mode)
