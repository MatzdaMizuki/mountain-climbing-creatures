# ==========================================================================
# MIXED FILE: course case-study code + my Part B additions.
# Course code (provided): the Motor and Creature classes, the genome-to-URDF
# conversion, and the flat-plane distance fitness.
# My code (Part B): the mountain-climbing fitness tracking, marked
# "[MY CODE, Part B]" inside the Creature class. It is a "fly-proof" fitness:
# it measures horizontal progress towards the peak, so jumping straight up
# earns nothing. See README.md for why.
# ==========================================================================
"""
Creature: ties the whole genetic-encoding pipeline together.

A Creature owns a random genome, and can turn it into:
  - flat links     (one URDFLink per gene)          -> get_flat_links()
  - expanded links (one per actual robot body part) -> get_expanded_links()
  - URDF XML        (loadable by pybullet)           -> to_xml()

This is the dna -> creature conversion: random numbers become a real robot.
"""
import numpy as np
from enum import Enum
import genome
from xml.dom.minidom import getDOMImplementation


class MotorType(Enum):
    PULSE = 1   # square wave
    SINE = 2    # sine wave


class Motor:
    """A genetically-parameterised signal generator that drives one joint motor.

    control_waveform (0-1) picks the wave shape; control_amp and control_freq set
    its amplitude and how fast the phase advances. get_output() returns the next
    sample of the wave, advancing the phase each call."""

    def __init__(self, control_waveform, control_amp, control_freq):
        if control_waveform <= 0.5:
            self.motor_type = MotorType.PULSE
        else:
            self.motor_type = MotorType.SINE
        self.amp = control_amp
        self.freq = control_freq
        self.phase = 0

    def get_output(self):
        self.phase = (self.phase + self.freq) % (np.pi * 2)
        if self.motor_type == MotorType.PULSE:
            output = 1 if self.phase < np.pi else -1
        else:  # SINE
            output = np.sin(self.phase)
        return output


class Creature:
    # [COURSE CODE] This class comes from the course case study. Only the parts
    # marked "[MY CODE, Part B]" below are mine (the climbing fitness).
    def __init__(self, gene_count):
        self.spec = genome.Genome.get_gene_spec()
        self.dna = genome.Genome.get_random_genome(len(self.spec), gene_count)
        self.flat_links = None
        self.exp_links = None
        self.motors = None
        self.start_position = None
        self.last_position = None
        # --- [MY CODE, Part B] mountain-climbing fitness tracking ---
        self.start_horizontal_dist = None  # horizontal distance to peak at drop-in
        self.min_horizontal_dist = None    # closest horizontal approach to peak axis
        self.max_height = None             # highest z reached (for cheat/flight analysis)

    def get_flat_links(self):
        """Interpret the genome into a flat list of URDFLinks (cached)."""
        if self.flat_links is None:
            gdicts = genome.Genome.get_genome_dicts(self.dna, self.spec)
            self.flat_links = genome.Genome.genome_to_links(gdicts)
        return self.flat_links

    def get_expanded_links(self):
        """Expand the flat links (applying recursion + unique naming) into the
        full body part list (cached)."""
        self.get_flat_links()
        if self.exp_links is not None:
            return self.exp_links
        exp_links = [self.flat_links[0]]
        genome.Genome.expandLinks(self.flat_links[0],
                                  self.flat_links[0].name,
                                  self.flat_links,
                                  exp_links)
        self.exp_links = exp_links
        return self.exp_links

    def update_dna(self, dna):
        """Replace the genome and reset all derived state, so the creature is
        rebuilt from the new DNA the next time it's used."""
        self.dna = dna
        self.flat_links = None
        self.exp_links = None
        self.motors = None
        self.start_position = None
        self.last_position = None
        # [MY CODE, Part B] also reset the climbing-fitness state
        self.start_horizontal_dist = None
        self.min_horizontal_dist = None
        self.max_height = None

    def update_position(self, pos):
        """Record the creature's position during simulation. The first call sets
        the start position; later calls update the most-recent (last) position."""
        if self.start_position is None:
            self.start_position = pos
        else:
            self.last_position = pos

    def get_distance_travelled(self):
        """Fitness: Euclidean distance between start and last position."""
        if self.start_position is None or self.last_position is None:
            return 0
        p1 = np.asarray(self.start_position)
        p2 = np.asarray(self.last_position)
        dist = np.linalg.norm(p1 - p2)
        return dist

    # ---- [MY CODE, Part B] mountain-climbing fitness ----
    # (update_climb, get_mountain_fitness and get_height_climbed are mine)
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

    # ---- end of my Part B code. Everything else in this class is course code ----

    def get_motors(self):
        """Build one Motor per joint (i.e. per expanded link except the root),
        reading each link's control genes (cached)."""
        self.get_expanded_links()
        if self.motors is None:
            motors = []
            for i in range(1, len(self.exp_links)):
                l = self.exp_links[i]
                m = Motor(l.control_waveform, l.control_amp, l.control_freq)
                motors.append(m)
            self.motors = motors
        return self.motors

    def to_xml(self):
        """Render the expanded links into a URDF <robot> XML string."""
        self.get_expanded_links()
        domimpl = getDOMImplementation()
        adom = domimpl.createDocument(None, "start", None)
        robot_tag = adom.createElement("robot")

        # one <link> tag per body part
        for link in self.exp_links:
            robot_tag.appendChild(link.to_link_element(adom))

        # one <joint> per body part, except the root (it has no parent)
        first = True
        for link in self.exp_links:
            if first:
                first = False
                continue
            robot_tag.appendChild(link.to_joint_element(adom))

        robot_tag.setAttribute("name", "pepe")  # the robot needs a name
        return '<?xml version="1.0"?>' + robot_tag.toprettyxml()
