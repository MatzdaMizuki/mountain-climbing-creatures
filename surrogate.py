# ==========================================================================
# MY CODE (Part B project).
# The learned surrogate model ("evolving in imagination"): body features
# plus a small neural network that predicts climbing fitness without physics.
# ==========================================================================
"""
Part B (exceptional) -- a learned surrogate "world model" of the climbing task.

The expensive part of the GA is the pybullet evaluation. Here we learn a cheap
model that predicts a creature's climbing fitness directly from features of its
*phenotype* (body + controller), with no physics at all. The GA can then screen
many imagined offspring with the model and spend its limited physics budget only
on the ones the model rates highly -- "evolving in imagination". This is the
toy-scale version of using a learned world model to plan, and the first rung of
the graduation-project roadmap.

Features are computed from the expanded links (the decoded body), which is fast
and requires no simulation.
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

FEATURE_NAMES = [
    "n_links", "n_genes", "total_mass", "mean_len", "std_len", "mean_radius",
    "mean_recur", "mean_freq", "std_freq", "mean_amp", "frac_sine",
    "mean_joint_spread", "frac_axis_x", "frac_axis_y", "frac_axis_z",
]

"Part 1 read/measures a creature shape. Turning a creature into 15 numbers"
def creature_features(cr): # Turning a creature into 15 numbers
    # Body-shape features: count, size, thickness mass. mass uses the cylinder-volume formula summed over parts
    # motor / joint stats over the non-root links (those that have a joint+motor)
    """Fixed-length feature vector describing a creature, computed without any
    simulation. Summarises how big/heavy/limbed the body is and how its motors
    are tuned -- the things that plausibly drive climbing ability."""
    links = cr.get_expanded_links() # the actual body parts (decoded from genes)
    n_links = len(links) # how many parts
    lengths = np.array([l.link_length for l in links]) # length of each part
    radii = np.array([l.link_radius for l in links]) # thickness of each part
    recur = np.array([l.recur for l in links]) # how many times parts repeat
    mass = float(np.sum(np.pi * radii ** 2 * lengths)) # total volume as mass (cylinders)

    
    """Motor/joint features: how the "muscle" are tuned — their speed, strength, wave type, and how the joints are laid out.
    the if child else .... guards handle a one-part creature that has no motors (avoids crashing on empty arrays)
    Returns exactly 15 numbers (matching FEATURE_NAMES) a fixed-length "fingerprint" of the creature. 
    Fixed-length matters: creatures have different numbers of parts, but the net needs the same-size input every time,
    so everything is reduced to means/stds/fractions.
    """
    child = links[1:] if n_links > 1 else [] # every part EXCEPT the root has a motor
    freqs = np.array([l.control_freq for l in child]) if child else np.array([0.0]) # motor speeds
    amps = np.array([l.control_amp for l in child]) if child else np.array([0.0]) # motor strength
    waves = np.array([l.control_waveform for l in child]) if child else np.array([0.0]) # motor wave shapes
    frac_sine = float(np.mean(waves > 0.5)) if child else 0.0 # what fraction are single (vs pulse) motors
    spread = np.array([abs(l.joint_origin_xyz_1) + abs(l.joint_origin_xyz_2) 
                       + abs(l.joint_origin_xyz_3) for l in child]) if child else np.array([0.0]) # how far joints sit from parent
    axes = np.array([int(l.joint_axis_xyz * 3) % 3 for l in child]) if child else np.array([0]) # which axis (x/y/z) each joint rotates on

    
    return np.array([
        n_links, len(cr.dna), mass, lengths.mean(), lengths.std(), radii.mean(),
        recur.mean(), freqs.mean(), freqs.std(), amps.mean(), frac_sine,
        spread.mean(), np.mean(axes == 0), np.mean(axes == 1), np.mean(axes == 2),
    ], dtype=float)

" Part 2 the model itself"
class Surrogate: # the model itself
    """A small neural-network regressor from creature features to climbing
    fitness, retrained as new (creature, real fitness) pairs arrive.
    X and y are the growing training set: X = creature finger prints, y = their true 
    fitness from real simulation"""

    def __init__(self, min_train=20, seed=0):
        self.X, self.y = [], [] # X = feature vectores, y = real fitness (training data)
        self.model = None # no model until we have enough data
        self.min_train = min_train # don't train until this many examples collected
        self.seed = seed
    
    """ add is called after each real simulation to record a (fingerprint -> true fitness) example"""
    def add(self, cr, fitness):
        self.X.append(creature_features(cr)) # store the fingerprint
        self.y.append(float(fitness)) # store the real (simulated) fitness

    """fit retains from scratch on all accumulated data. Two pieces chained by make_pipeline:
    * StandardScaler — rescales each feature to mean 0, std 1. Needed because the raw features are on wildly different scales
    (mass might be 3.0, n_links might be 12); without scaling the net over-weights the big numbers.
    * MLPRegressor(hidden_layer_sizes=(64,32)) — a small neural net, two hidden layers of 64 then 32 neurons.
    max_iter=800=training passes; alpha=1e-3 = regularization (discourage overfitting); random_state=seed = reproducible"""
    def fit(self):
        if len(self.y) < self.min_train:
            self.model = None
            return
        self.model = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=800,
                         random_state=self.seed, alpha=1e-3))
        self.model.fit(np.array(self.X), np.array(self.y))
    "Part 3 using the model"
    """ Given a batch of new creatures, fingerprint them and return predicted fitness"""
    def predict(self, creatures):
        """Predicted fitness for a list of creatures. Before enough data has been
        collected the model is undefined, so we return zeros (random screening)."""
        if self.model is None:
            return np.zeros(len(creatures))
        feats = np.array([creature_features(c) for c in creatures])
        return self.model.predict(feats)

    def rank_accuracy(self, creatures, true_fits):
        """Spearman rank correlation between predicted and true fitness -- how
        well the model would order a fresh batch of offspring."""
        if self.model is None or len(creatures) < 3:
            return float("nan")
        pred = self.predict(creatures)
        tr = np.array(true_fits)
        # Spearman = Pearson on ranks
        pr = np.argsort(np.argsort(pred))
        trr = np.argsort(np.argsort(tr))
        if pr.std() == 0 or trr.std() == 0:
            return float("nan")
        return float(np.corrcoef(pr, trr)[0, 1])
