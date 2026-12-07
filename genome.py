# ==========================================================================
# PROVIDED CODE (course case study) - not my original work.
# Role: genome representation and the genetic operators (crossover, mutation).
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
Genome: random genome generation and the gene specification.

Vocabulary (from the worksheet):
  - a GENE is a list (numpy array) of numbers in the range 0-1
  - a GENOME is a list of genes
  - the GENE SPEC names each slot in a gene and gives it a scale, so a raw
    0-1 value can be turned into a meaningful, named, scaled parameter
  - a GENE DICT maps parameter names -> scaled values for one gene
  - a URDFLink is one (recursive) link in a flat link list; expandLinks turns
    a flat list of URDFLinks into a complete, uniquely-named expanded list
"""
import copy
import random
import numpy as np


class Genome():
    @staticmethod
    def get_random_gene(length):
        """Return a gene: a numpy array of `length` random floats in [0, 1)."""
        gene = np.array([np.random.random() for i in range(length)])
        return gene

    @staticmethod
    def get_random_genome(gene_length, gene_count):
        """Return a genome: a list of `gene_count` genes, each `gene_length` long."""
        genome = [Genome.get_random_gene(gene_length) for i in range(gene_count)]
        return genome

    @staticmethod
    def get_gene_spec():
        """The gene specification: parameter names, their scales, and the index
        of the value in the gene they read from."""
        gene_spec = {
            "link-shape": {"scale": 1},
            "link-length": {"scale": 1},
            "link-radius": {"scale": 1},
            "link-recurrence": {"scale": 4},
            "link-mass": {"scale": 1},
            "joint-type": {"scale": 1},
            "joint-parent": {"scale": 1},
            "joint-axis-xyz": {"scale": 1},
            "joint-origin-rpy-1": {"scale": np.pi * 2},
            "joint-origin-rpy-2": {"scale": np.pi * 2},
            "joint-origin-rpy-3": {"scale": np.pi * 2},
            "joint-origin-xyz-1": {"scale": 1},
            "joint-origin-xyz-2": {"scale": 1},
            "joint-origin-xyz-3": {"scale": 1},
            "control-waveform": {"scale": 1},
            "control-amp": {"scale": 0.25},
            "control-freq": {"scale": 1},
        }
        ind = 0
        for key in gene_spec.keys():
            gene_spec[key]["ind"] = ind
            ind = ind + 1
        return gene_spec

    @staticmethod
    def get_gene_dict(gene, spec):
        """Convert one gene + spec into a dict of {param_name: scaled_value}."""
        gdict = {}
        for key in spec:
            ind = spec[key]["ind"]
            scale = spec[key]["scale"]
            gdict[key] = gene[ind] * scale
        return gdict

    @staticmethod
    def get_genome_dicts(genome, spec):
        """Convert a whole genome (list of genes) into a list of gene dicts."""
        gdicts = []
        for gene in genome:
            gdicts.append(Genome.get_gene_dict(gene, spec))
        return gdicts

    @staticmethod
    def genome_to_links(gdicts):
        """Interpret a list of genome dicts into a flat list of URDFLinks (one
        per gene). Each link gets a unique name from a counter, and chooses its
        parent from the links created so far (a developmental process: a link
        can only attach to a link that already exists). The first link is the
        base link, so its parent is set to "None"."""
        links = []
        link_ind = 0
        parent_names = [str(link_ind)]
        for gdict in gdicts:
            link_name = str(link_ind)
            # joint-parent (0-1) selects from the parents available so far
            parent_ind = gdict["joint-parent"] * len(parent_names)
            parent_name = parent_names[int(parent_ind)]
            recur = gdict["link-recurrence"]
            link = URDFLink(
                name=link_name,
                parent_name=parent_name,
                recur=recur + 1,
                link_length=gdict["link-length"],
                link_radius=gdict["link-radius"],
                link_mass=gdict["link-mass"],
                joint_type=gdict["joint-type"],
                joint_parent=gdict["joint-parent"],
                joint_axis_xyz=gdict["joint-axis-xyz"],
                joint_origin_rpy_1=gdict["joint-origin-rpy-1"],
                joint_origin_rpy_2=gdict["joint-origin-rpy-2"],
                joint_origin_rpy_3=gdict["joint-origin-rpy-3"],
                joint_origin_xyz_1=gdict["joint-origin-xyz-1"],
                joint_origin_xyz_2=gdict["joint-origin-xyz-2"],
                joint_origin_xyz_3=gdict["joint-origin-xyz-3"],
                control_waveform=gdict["control-waveform"],
                control_amp=gdict["control-amp"],
                control_freq=gdict["control-freq"],
            )
            links.append(link)
            if link_ind != 0:   # don't re-add the first link as a parent option
                parent_names.append(link_name)
            link_ind = link_ind + 1

        if links:
            links[0].parent_name = "None"   # base link has no parent
        return links

    # ---- genetic operators (lab 42140) ----

    @staticmethod
    def crossover(g1, g2):
        """Combine two genomes: take a random tail of g1 and append a random
        tail of g2. Cutting at most len-1 guarantees at least one gene from g1,
        so the result is never empty. Capped at len(g1) to stop genomes growing
        unbounded over generations."""
        x1 = random.randint(0, len(g1) - 1)
        x2 = random.randint(0, len(g2) - 1)
        g3 = np.concatenate((g1[x1:], g2[x2:]))
        if len(g3) > len(g1):
            g3 = g3[0:len(g1)]
        return g3

    @staticmethod
    def point_mutate(genome, rate, amount):
        """Point mutation: with probability `rate`, nudge each value by a random
        amount in [-amount, amount]. Works on a copy; clamps values to [0, 1)."""
        new_genome = copy.copy(genome)
        for gene in new_genome:
            for i in range(len(gene)):
                if np.random.rand() < rate:
                    gene[i] = gene[i] + np.random.uniform(-amount, amount)
        new_genome = np.clip(new_genome, 0.0, 1.0)
        # gene values must stay strictly below 1.0
        new_genome[new_genome == 1.0] = 0.9999999
        return new_genome

    @staticmethod
    def shrink_mutate(genome, rate):
        """With probability `rate`, delete a random gene -- but never shrink a
        genome that already has a single gene."""
        if len(genome) == 1:
            return copy.copy(genome)
        if np.random.rand() < rate:
            ind = np.random.randint(len(genome))
            new_genome = np.delete(genome, ind, 0)
            return new_genome
        return copy.copy(genome)

    @staticmethod
    def grow_mutate(genome, rate):
        """With probability `rate`, append a new random gene to the genome."""
        if np.random.rand() < rate:
            gene = Genome.get_random_gene(len(genome[0]))
            new_genome = np.append(genome, [gene], axis=0)
            return new_genome
        return copy.copy(genome)

    @staticmethod
    def to_csv(dna, csv_file):
        """Write a genome to CSV: one gene per line, values comma-separated."""
        csv_str = ""
        for gene in dna:
            for val in gene:
                csv_str = csv_str + str(val) + ","
            csv_str = csv_str + "\n"
        with open(csv_file, 'w') as f:
            f.write(csv_str)

    @staticmethod
    def from_csv(filename):
        """Read a genome back from a CSV written by to_csv."""
        csv_str = ''
        with open(filename) as f:
            csv_str = f.read()
        dna = []
        lines = csv_str.split('\n')
        for line in lines:
            vals = line.split(',')
            gene = [float(v) for v in vals if v != '']
            if len(gene) > 0:
                dna.append(gene)
        return dna

    @staticmethod
    def expandLinks(parent_link, uniq_parent_name, flat_links, exp_links):
        """Expand a flat list of (recursive) URDFLinks into exp_links.

        For each child of parent_link, repeat it child.recur times. Each copy
        gets a UNIQUE name (original name + the current length of exp_links) and
        has its parent_name rewired to the unique name of its parent, so the
        tree stays connected. The recursion then expands that copy's subtree.

        Unique names matter because the links become <link> tags in a URDF, and
        joints reference links by name -- duplicate names would be invalid.
        """
        children = [l for l in flat_links if l.parent_name == parent_link.name]
        sibling_ind = 1
        for c in children:
            for r in range(int(c.recur)):
                sibling_ind = sibling_ind + 1
                c_copy = copy.copy(c)
                c_copy.parent_name = uniq_parent_name
                uniq_name = c_copy.name + str(len(exp_links))
                c_copy.name = uniq_name
                c_copy.sibling_ind = sibling_ind
                exp_links.append(c_copy)
                # guard against a degenerate link joined to itself, which would
                # recurse forever / produce an invalid URDF (matches the course)
                assert c.parent_name != c.name, \
                    "Genome::expandLinks: link joined to itself: " + c.name + " joins " + c.parent_name
                Genome.expandLinks(c, uniq_name, flat_links, exp_links)


class URDFLink:
    """One link in a flat link list. As well as the graph fields (name,
    parent_name, recur) it now carries every parameter from the gene spec, so a
    link can describe its own geometry, joint and motor, and export itself to
    URDF XML. Every parameter has a default so older tests that pass only
    name/parent_name/recur keep working."""

    def __init__(self, name, parent_name, recur,
                 link_length=0.1,
                 link_radius=0.1,
                 link_mass=0.1,
                 joint_type=0.1,
                 joint_parent=0.1,
                 joint_axis_xyz=0.1,
                 joint_origin_rpy_1=0.1,
                 joint_origin_rpy_2=0.1,
                 joint_origin_rpy_3=0.1,
                 joint_origin_xyz_1=0.1,
                 joint_origin_xyz_2=0.1,
                 joint_origin_xyz_3=0.1,
                 control_waveform=0.1,
                 control_amp=0.1,
                 control_freq=0.1):
        self.name = name
        self.parent_name = parent_name
        self.recur = recur
        self.link_length = link_length
        self.link_radius = link_radius
        self.link_mass = link_mass
        self.joint_type = joint_type
        self.joint_parent = joint_parent
        self.joint_axis_xyz = joint_axis_xyz
        self.joint_origin_rpy_1 = joint_origin_rpy_1
        self.joint_origin_rpy_2 = joint_origin_rpy_2
        self.joint_origin_rpy_3 = joint_origin_rpy_3
        self.joint_origin_xyz_1 = joint_origin_xyz_1
        self.joint_origin_xyz_2 = joint_origin_xyz_2
        self.joint_origin_xyz_3 = joint_origin_xyz_3
        self.control_waveform = control_waveform
        self.control_amp = control_amp
        self.control_freq = control_freq
        self.sibling_ind = 1

    def to_link_element(self, adom):
        """Build the <link> XML element (visual + collision + inertial) using
        this link's geometry, as a cylinder. `adom` is the minidom document used
        to create elements."""
        link_tag = adom.createElement("link")
        link_tag.setAttribute("name", self.name)

        # visual
        vis_tag = adom.createElement("visual")
        geom_tag = adom.createElement("geometry")
        cyl_tag = adom.createElement("cylinder")
        cyl_tag.setAttribute("length", str(self.link_length))
        cyl_tag.setAttribute("radius", str(self.link_radius))
        geom_tag.appendChild(cyl_tag)
        vis_tag.appendChild(geom_tag)

        # collision (same shape as the visual)
        coll_tag = adom.createElement("collision")
        c_geom_tag = adom.createElement("geometry")
        c_cyl_tag = adom.createElement("cylinder")
        c_cyl_tag.setAttribute("length", str(self.link_length))
        c_cyl_tag.setAttribute("radius", str(self.link_radius))
        c_geom_tag.appendChild(c_cyl_tag)
        coll_tag.appendChild(c_geom_tag)

        # inertial: mass scaled by the cylinder volume, fixed diagonal inertia
        inertial_tag = adom.createElement("inertial")
        mass_tag = adom.createElement("mass")
        # mass ~ cylinder volume (pi r^2 * length), matching the course sample
        mass = np.pi * (self.link_radius ** 2) * self.link_length
        mass_tag.setAttribute("value", str(mass))
        inertia_tag = adom.createElement("inertia")
        inertia_tag.setAttribute("ixx", "0.03")
        inertia_tag.setAttribute("iyy", "0.03")
        inertia_tag.setAttribute("izz", "0.03")
        inertia_tag.setAttribute("ixy", "0")
        inertia_tag.setAttribute("ixz", "0")
        inertia_tag.setAttribute("iyz", "0")
        inertial_tag.appendChild(mass_tag)
        inertial_tag.appendChild(inertia_tag)

        link_tag.appendChild(vis_tag)
        link_tag.appendChild(coll_tag)
        link_tag.appendChild(inertial_tag)
        return link_tag

    def to_joint_element(self, adom):
        """Build the <joint> XML element connecting this link (child) to its
        parent. Uses the joint-related gene parameters for axis and origin."""
        joint_tag = adom.createElement("joint")
        joint_tag.setAttribute("name", self.name + "_to_" + self.parent_name)
        joint_tag.setAttribute("type", "revolute")

        parent_tag = adom.createElement("parent")
        parent_tag.setAttribute("link", self.parent_name)
        child_tag = adom.createElement("child")
        child_tag.setAttribute("link", self.name)

        # joint-axis-xyz (0-1) picks one of the three principal axes
        axis_strs = ["1 0 0", "0 1 0", "0 0 1"]
        axis = axis_strs[int(self.joint_axis_xyz * 3) % 3]
        axis_tag = adom.createElement("axis")
        axis_tag.setAttribute("xyz", axis)

        limit_tag = adom.createElement("limit")
        limit_tag.setAttribute("effort", "1")
        limit_tag.setAttribute("lower", "-3.1415")
        limit_tag.setAttribute("upper", "3.1415")
        limit_tag.setAttribute("velocity", "1")

        orig_tag = adom.createElement("origin")
        # spread recurrent siblings apart: scale the first rpy by sibling_ind so
        # repeated limbs sit at different rotational offsets instead of overlapping
        rpy1 = self.joint_origin_rpy_1 * self.sibling_ind
        rpy = f"{rpy1} {self.joint_origin_rpy_2} {self.joint_origin_rpy_3}"
        xyz = f"{self.joint_origin_xyz_1} {self.joint_origin_xyz_2} {self.joint_origin_xyz_3}"
        orig_tag.setAttribute("rpy", rpy)
        orig_tag.setAttribute("xyz", xyz)

        joint_tag.appendChild(parent_tag)
        joint_tag.appendChild(child_tag)
        joint_tag.appendChild(axis_tag)
        joint_tag.appendChild(limit_tag)
        joint_tag.appendChild(orig_tag)
        return joint_tag
