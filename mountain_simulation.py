# ==========================================================================
# MY CODE (Part B project), except where marked "[ADAPTED FROM COURSE CODE]".
# Headless mountain arena + climbing evaluation + the world-aware controller.
# The mountain mesh itself (src/shapes/gaussian_pyramid.*) is provided by the course.
# ==========================================================================
"""
Part B -- mountain-climbing simulation  (code written for the coursework).

This is the Part B replacement for the flat-plane `simulation.py`. It drops each
creature into the sandbox + Gaussian mountain arena (the environment provided in
`src/cw-envt.py`) and scores it on how far up the mountain it climbs.

Design decisions that are mine (not template code):
  * The static world (arena walls, floor, mountain mesh) is built ONCE and only
    the creature body is reloaded between evaluations, so a whole GA run does not
    pay to re-import the mountain mesh hundreds of times.
  * The creature is dropped at a fixed spot on the flat floor at the foot of the
    mountain, so climbing -- not luck of the landing -- is what fitness measures.
  * Fitness is the fly-proof "closeness to peak" metric implemented in
    creature.get_mountain_fitness().
"""
import os
import pybullet as p

import creature

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES_DIR = os.path.join(HERE, "src", "shapes")

# Mountain geometry -- must match src/prepare_shapes.py generate_gaussian_pyramid4
PEAK_HEIGHT = 5.0      # Gaussian amplitude of the mesh
SIGMA = 3.0            # Gaussian width of the mesh
MOUNTAIN_Z = -1.0      # the mesh is loaded this far below the floor
ARENA_SIZE = 20        # sandbox side length


class MountainSimulation:
    def __init__(self, sim_id=0):
        self.physicsClientId = p.connect(p.DIRECT)
        self.sim_id = sim_id
        self.creature_id = None
        self.motor_force = 5     # joint motor strength; varied in encoding experiments
        # controller decoding scheme: "open" = blind open-loop oscillators (the
        # course baseline); "world_aware" = closed-loop policy that senses its
        # distance to the peak and steers its gait uphill (advanced experiment).
        self.controller_mode = "open"
        self._build_world()

    # ---- [ADAPTED FROM COURSE CODE] world construction ----
    # The arena walls, floor and mountain loading below are adapted from the
    # course environment file (cw-envt.py), rewritten to run headless.

    def _make_arena(self, arena_size=ARENA_SIZE, wall_height=1):
        pid = self.physicsClientId
        wall_thickness = 0.5
        floor_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[arena_size / 2, arena_size / 2, wall_thickness],
            physicsClientId=pid)
        floor_vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[arena_size / 2, arena_size / 2, wall_thickness],
            rgbaColor=[1, 1, 0, 1], physicsClientId=pid)
        p.createMultiBody(0, floor_col, floor_vis, [0, 0, -wall_thickness],
                          physicsClientId=pid)

        for (hx, hy, px, py) in [
            (arena_size / 2, wall_thickness / 2, 0, arena_size / 2),
            (arena_size / 2, wall_thickness / 2, 0, -arena_size / 2),
            (wall_thickness / 2, arena_size / 2, arena_size / 2, 0),
            (wall_thickness / 2, arena_size / 2, -arena_size / 2, 0)]:
            col = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=[hx, hy, wall_height / 2], physicsClientId=pid)
            vis = p.createVisualShape(
                p.GEOM_BOX, halfExtents=[hx, hy, wall_height / 2],
                rgbaColor=[0.7, 0.7, 0.7, 1], physicsClientId=pid)
            p.createMultiBody(0, col, vis, [px, py, wall_height / 2], physicsClientId=pid)
    
    def _build_world(self):
        pid = self.physicsClientId
        p.resetSimulation(physicsClientId=pid)
        p.setPhysicsEngineParameter(enableFileCaching=0, physicsClientId=pid)
        p.setGravity(0, 0, -10, physicsClientId=pid)
        self._make_arena()
        p.setAdditionalSearchPath(SHAPES_DIR, physicsClientId=pid)
        p.loadURDF("gaussian_pyramid.urdf", [0, 0, MOUNTAIN_Z],
                   p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=1,
                   physicsClientId=pid)
        self.creature_id = None

    # ---- [MY CODE] evaluation, climbing fitness and world-aware controller ----

    def run_creature(self, cr, iterations=1500, start_xy=(0, -6)):
        """Drop `cr` at the foot of the mountain and simulate it, recording its
        closest approach to the peak. One bad creature must not crash the run, so
        the physics is wrapped; a failed creature simply keeps fitness 0."""
        pid = self.physicsClientId
        try:
            if self.creature_id is not None:
                p.removeBody(self.creature_id, physicsClientId=pid)
                self.creature_id = None

            xml_file = os.path.join(HERE, "temp_mtn" + str(self.sim_id) + ".urdf")
            with open(xml_file, "w") as f:
                f.write(cr.to_xml())
            cid = p.loadURDF(xml_file, physicsClientId=pid)
            self.creature_id = cid
            p.resetBasePositionAndOrientation(
                cid, [start_xy[0], start_xy[1], 2.5], [0, 0, 0, 1], physicsClientId=pid)

            # per-run state for the closed-loop world-aware controller
            self._ctrl_dir = 1.0        # current gait direction (+1 / -1)
            self._ctrl_tick = 0         # control-tick counter
            self._ctrl_window_d = None  # distance to peak at the start of the window

            for step in range(iterations):
                p.stepSimulation(physicsClientId=pid)
                pos = p.getBasePositionAndOrientation(cid, physicsClientId=pid)[0]
                cr.update_climb(pos)
                if step % 24 == 0:
                    self.update_motors(cid, cr, pos)
        except Exception:
            print("sim failed, cr links:", len(cr.get_expanded_links()))

    def update_motors(self, cid, cr, pos):
        pid = self.physicsClientId
        force_scale = 1.0 # default: full power
        if self.controller_mode == "world_aware":
            # Closed-loop "rectifier": sense the radial velocity towards the peak
            # (change in horizontal distance since the last control tick). Drive
            # the motors at full power during strokes that REDUCE the distance to
            # the peak, and cut power during strokes that increase it. This
            # rectifies a creature's otherwise-symmetric oscillation into net
            # motion up the mountain, for any (arbitrary, evolved) morphology,
            # without needing any notion of the body's heading.
            d = (pos[0] ** 2 + pos[1] ** 2) ** 0.5 # radial distance to peak (x, y only)
            if self._ctrl_window_d is not None:
                moving_towards = d < self._ctrl_window_d # check if getting closer than last tick
                force_scale = 1.0 if moving_towards else 0.15 # GATE: 1.0 or 0.15
            self._ctrl_window_d = d # remember for next tick
        for jid in range(p.getNumJoints(cid, physicsClientId=pid)):
            m = cr.get_motors()[jid]
            p.setJointMotorControl2(cid, jid, controlMode=p.VELOCITY_CONTROL,
                                    targetVelocity=m.get_output(), # the blind oscillator
                                    force=self.motor_force * force_scale, # force scaled by the gate
                                    physicsClientId=pid)

    def eval_population(self, pop, iterations):
        for cr in pop.creatures:
            self.run_creature(cr, iterations)
