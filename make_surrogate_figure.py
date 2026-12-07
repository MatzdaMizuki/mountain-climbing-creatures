# ==========================================================================
# MY CODE (Part B project).
# Predicted-versus-actual figure for the surrogate model.
# ==========================================================================
"""
Part B (exceptional) -- evidence figure for the surrogate world-model study.

Builds a dataset of (creature features, real climbing fitness), measures how well
a model can predict the outcome (5-fold Spearman) and mere viability (AUC), and
saves a predicted-vs-actual scatter to results/figures/fig_surrogate.png plus the
headline numbers to results/surrogate.json (so the report cannot drift).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pybullet as p

import creature
from mountain_simulation import MountainSimulation
from surrogate import creature_features
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier # it does NOT import the neural net (Surrogate)
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIGS = os.path.join(RESULTS, "figures")


def spearman(a, b):
    ar = np.argsort(np.argsort(a)); br = np.argsort(np.argsort(b))
    return float(np.corrcoef(ar, br)[0, 1])


def main():
    os.makedirs(FIGS, exist_ok=True)
    sim = MountainSimulation()
    np.random.seed(0)
    X, y = [], []
    """Step 1 build a truth dataset
    It creates 500 random creatures, really simulates eac on the mountain, and recores two things per creature:
    X = the 15 body features, y = the true climbing fitness in meters. This y is the ground truth the surrogate must try to reproduce."""
    N = 500
    for _ in range(N):
        c = creature.Creature(gene_count=int(np.random.randint(2, 7))) # a random creature
        sim.run_creature(c, iterations=1200) # ACTUALLY simulate it
        X.append(creature_features(c)); y.append(c.get_mountain_fitness()) # its 15 features (the model's input)
    X, y = np.array(X), np.array(y) #its REAL fitness in meters (the truth)
    p.disconnect(sim.physicsClientId)

    """ Step 2 predict fitness without using each creature's own simulation
    5-fold cross-validation. It splits the 500 creatures into 5 groups; to predict each group, it trans a model on the other 4 groups.
    So every prediction is for a creature the odel never saw during training — an honest, held-out test (no cheating by memorizing).
    pred is the predicted fitness in meters; rank_acc is the Spearman rank correlation between predicted and actual."""
    pred = cross_val_predict(RandomForestRegressor(n_estimators=200, random_state=0),
                             X, y, cv=5) # predicted fitness (m)
    rank_acc = spearman(pred, y) # how well pred matches
    
    """Step 4 second and easier test
    Since predicting the exact meters failed (bottom of this file), it asks an easier yes/no question:
    can the model at least predict viability — whether a creature moves at all? Measured by AUC (1.0=perfect, 0.5=coin flip).
    Result: 0.53 - basically a coin flip. So it can't even do the easy version.
    """
    alive = (y > 0.05).astype(int) # did the creature move at all?
    proba = cross_val_predict(RandomForestClassifier(n_estimators=300, random_state=0),
                              X, alive, cv=5, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(alive, proba))

    """Step 3 scatter plot
    Actual meters on x-axis, predicted meters on the y-axis.
    The dashed grey diagonal is where a perfect surrogate would land (predicted = actual).
    If points hugging the diagonal-> good predictions.
    If points scattered in a shapeless cloud -> the model can't predict (result was cloud)
    """
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.scatter(y, pred, s=10, alpha=0.4, color="#4c72b0")
    lim = max(y.max(), pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="grey", lw=1)
    ax.set_xlabel("actual climbing fitness (m)")
    ax.set_ylabel("surrogate-predicted fitness (m)")
    ax.set_title(f"Surrogate cannot predict outcome\n(Spearman rank corr = {rank_acc:.2f}, N={N})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_surrogate.png"), dpi=130)
    plt.close(fig)

    """Step 5 save the numbers
    The result from step 3 and step 4 are written to results/surrogate.json.
    """
    out = {"n": N, "rank_acc": round(rank_acc, 3), "viability_auc": round(auc, 3),
           "frac_viable": round(float(alive.mean()), 3)}
    with open(os.path.join(RESULTS, "surrogate.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote fig_surrogate.png and surrogate.json:", out)


if __name__ == "__main__":
    main()
