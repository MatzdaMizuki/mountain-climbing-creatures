"""
Part B climbing fitness (excerpt of my additions to creature.py).

In my coursework these methods sit inside the course-provided `Creature` class.
That class also contains starter code that I may not redistribute, so only my own
additions are published here, as a small standalone class. Code that calls
`creature.Creature` (mountain_ga.py, mountain_simulation.py, surrogate.py) expects
the course `Creature` class with these methods added.
"""
import numpy as np


class ClimbFitness:
    def __init__(self):
        # Part B (mountain climbing) fitness tracking
        self.start_horizontal_dist = None  # horizontal distance to peak at drop-in
        self.min_horizontal_dist = None    # closest horizontal approach to peak axis
        self.max_height = None             # highest z reached (for cheat/flight analysis)

    # ---- Part B: mountain-climbing fitness ----
    # Fitness rewards horizontal closeness to the mountain's peak axis (0, 0).
    # This is deliberately fly-proof: a creature cannot reduce its horizontal
    # distance to the summit by launching straight up, so raw altitude gained by
    # flipping/jumping earns nothing -- it must physically traverse the slope.

    def update_climb(self, pos):
        """Record the starting horizontal distance to the peak axis (first call),
        the closest horizontal approach reached, and the highest point reached
        (the last is only used for cheat/flight diagnostics)."""
        d = float(np.hypot(pos[0], pos[1]))
        if self.start_horizontal_dist is None:
            self.start_horizontal_dist = d
        if self.min_horizontal_dist is None or d < self.min_horizontal_dist:
            self.min_horizontal_dist = d
        if self.max_height is None or pos[2] > self.max_height:
            self.max_height = pos[2]

    def get_mountain_fitness(self):
        """Fitness = horizontal progress made towards the peak axis (0, 0),
        in metres: start distance minus closest distance ever reached.

        Because the peak sits on the axis and the mountain is a solid Gaussian
        cone, getting horizontally closer to the axis *is* getting higher up the
        mountain. Crucially it is fly-proof: a creature cannot shrink its (x, y)
        distance to the summit by launching straight up, so height gained by
        flipping or jumping earns nothing -- it must traverse the slope. The
        metric is smooth from the first step, giving the GA a usable gradient
        even before any creature reaches the mountain itself."""
        if self.min_horizontal_dist is None or self.start_horizontal_dist is None:
            return 0.0
        return float(max(self.start_horizontal_dist - self.min_horizontal_dist, 0.0))

    def get_height_climbed(self, peak_height=5.0, sigma=3.0, base_offset=1.0):
        """Interpretability helper (not used for selection): convert the closest
        horizontal approach into metres of altitude up the Gaussian mountain,
        z(d) = peak_height * exp(-d^2 / 2 sigma^2) - base_offset, clamped >= 0."""
        if self.min_horizontal_dist is None:
            return 0.0
        d = self.min_horizontal_dist
        return float(max(peak_height * np.exp(-(d ** 2) / (2 * sigma ** 2)) - base_offset, 0.0))
