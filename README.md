# Evolving Mountain-Climbing Virtual Creatures

A genetic algorithm that evolves jointed virtual creatures to climb a mountain in a physics simulation, plus two "world-model" extensions (a closed-loop controller and a learned surrogate model). Both extensions are reported honestly: **neither beat the baseline**, and the write-up says why.

*University of London (Goldsmiths) BSc Computer Science, CM3020 Artificial Intelligence, Coursework Part B.*

## The idea

[Sims (1994)](https://www.karlsims.com/papers/siggraph94.pdf) evolved jointed creatures that learn to swim, walk and jump. This project asks a harder question: can a creature whose **body plan is itself evolving** learn to climb an increasingly steep slope, here a 5 m Gaussian cone-shaped mountain?

I also framed it as a small test bed for the "world model" idea ([Ha & Schmidhuber, 2018](https://arxiv.org/abs/1803.10122)): recognise and predict the environment instead of reacting blindly. This is the same perceive-and-predict pattern that is now central to autonomous driving.

## How it works

- **Simulation:** PyBullet, run headless (`p.DIRECT`). The walls, floor and Gaussian mountain mesh are built once; only the creature body is reloaded between evaluations, so hundreds of creatures can be scored per run.
- **Creatures:** jointed bodies decoded from a genome of genes, each gene adding limbs and joints.
- **Evolution:** a standard genetic algorithm with selection, crossover and mutation.

### A cheat-proof fitness function

Scoring raw height would reward creatures that simply jump straight up. Instead, fitness is computed in two steps:

1. Track the creature's **closest horizontal (x-y) approach to the peak axis** over the whole run, ignoring height.
2. Map that distance to metres of altitude using the smooth cone profile.

Vertical jumping therefore scores zero: the creature has to physically travel inward and upward. This differs from the provided starter code in two ways:

| | Starter code | This project |
|---|---|---|
| Distance | 3D distance (x, y, z) | Horizontal (x, y) first, then altitude |
| Timing | Distance at the end of the run | Best moment reached (no penalty for slipping back) |

## Experiments

One-factor-at-a-time sweeps around a fixed baseline (population 20, 3 genes, mutation 0.25, motor force 5, 15 generations), each run with 4 random seeds and driven from a single script so all figures are directly comparable.

| Variable | Values swept | Origin |
|---|---|---|
| Population size | 10, 20, 30 | Existing parameter, systematically swept |
| Genome size (genes / limbs) | 2, 3, 5 | Existing parameter, systematically swept |
| Mutation rate | 0.10, 0.25, 0.40 | Existing parameter, systematically swept |
| Motor force | 2, 5, 10 | Hard-coded in the starter code; promoted to a variable |
| Controller | open-loop, closed-loop (world-aware) | My own addition |

### Results

| Group | Best setting | Mean best climb (m) | Std dev | Others (mean, std dev) |
|---|---|---|---|---|
| Population | 30 | 0.896 | 0.372 | 10: 0.666 (0.064), 20: 0.639 (0.109) |
| Mutation rate | 0.10 | 0.830 | 0.164 | 0.25: 0.639 (0.109), 0.40: 0.786 (0.356) |
| Genome size | 5 genes | 0.829 | 0.360 | 2: 0.496 (0.037), 3: 0.639 (0.109) |
| Motor force | 10 | 0.933 | 0.255 | 2: 0.769 (0.104), 5: 0.639 (0.109) |
| Controller | open-loop ≈ world-aware | 0.639 / 0.577 | 0.109 / 0.093 | statistical tie |

Best climbing fitness per generation, mean ± spread over 4 seeds:

| Population size | Genome size |
|---|---|
| ![Population size](figures/population_size.png) | ![Genome size](figures/genome_size.png) |

| Mutation rate | Motor strength |
|---|---|
| ![Mutation rate](figures/mutation_rate.png) | ![Motor strength](figures/motor_strength.png) |

**What I learned**

- **Bigger populations and bigger bodies climb higher.** A population of 30 gives more diverse body plans to select from, and 5 genes give more limbs and degrees of freedom to build a gait.
- **Low mutation (0.10) was the most consistent.** This is the usual exploration-versus-exploitation trade-off: too little mutation prevents new ideas, too much destroys good genomes.
- **More motor force helped on average but was the least reliable.** Force 10 climbed highest, but excessive torque often flips the creature over, which shows up as a large spread.
- **The winners also had the largest spread.** With only 4 seeds, these are *trends*, not statistically proven differences. More seeds and significance testing are the obvious next step.

## Extension 1: world-aware (closed-loop) controller

The starter template only had blind, open-loop oscillators. I built a controller that senses the creature's distance to the peak and modulates motor power on the fly.

**Result: a statistical tie with the blind controller** (about 0.64 m open-loop vs 0.58 m world-aware).

![Open-loop vs world-aware controller](figures/controller_open_vs_world_aware.png)

My interpretation: on a static task with a fixed goal, evolution bakes a good gait into the body itself, so handing the controller the goal signal adds little. A single scalar reading and no model of its own body also limits what feedback can do. Feedback should earn its keep only when the world actually changes during a run, which I did not test.

## Extension 2: surrogate world model ("evolving in imagination")

**Idea:** train a small neural network (MLP) on 15 body features to predict climbing fitness without running the physics. The genetic algorithm then breeds 4× more offspring, the surrogate screens them, and only the most promising candidates get a real simulation.

**Result: it did not work.** On 500 random creatures with 5-fold cross-validation, the predicted-versus-actual rank correlation (Spearman) was only **ρ = 0.14**, and classification of whether a creature moves at all was a coin flip (**AUC 0.53**). A stronger, independent RandomForest model failed the same way, which points to the task being chaotic rather than the model being weak: tiny differences in body and contact lead to very different outcomes (a butterfly effect), and body features alone do not determine climbing.

![Surrogate predicted vs actual fitness](figures/surrogate_predicted_vs_actual.png)

## Conclusions and future work

- **What worked:** a genetic algorithm in a mountain environment reliably evolves climbers from near zero to roughly 0.8–0.9 m up the mountain within 15 generations.
- **What did not:** both extensions were negative results. I think reporting that clearly is more useful than a cherry-picked success.
- **Next:** learn the environment's dynamics step by step in a latent space (a real world model), test the closed-loop controller in an environment that changes over time, and run more seeds with significance tests.

## About this repository

This repository contains the code I wrote for the project, together with the results and figures.

```
src/                        my Part B code
  mountain_simulation.py      headless mountain arena, climbing evaluation, world-aware controller
  mountain_ga.py              the climbing genetic algorithm (encoding modes, elitism, logging)
  run_experiments.py          runs the full experiment matrix (4 seeds) into results/
  plots.py                    figures from results/results.json
  surrogate.py                the learned surrogate model (features and MLP)
  surrogate_ga.py             the GA that screens offspring with the surrogate
  make_surrogate_figure.py    predicted-versus-actual figure
  cw_mountain_playback.py     GUI replay of a champion genome
  climb_fitness.py            my climbing-fitness methods (excerpt, see below)
champions/                  best genome found in each experiment (CSV)
results/                    raw results (results.json), summary table, surrogate metrics
figures/                    figures used in this README
```

**What is not included.** The starter code from the course (the genome, population, simulation and GA modules, and the mountain arena `cw-envt.py` with its mesh) is not mine to redistribute, so it is left out. My changes to the course `Creature` class are published separately in `src/climb_fitness.py`. This means the code here is for reading and review. It does not run on its own, because it imports the course modules. The results and figures are the actual output of my runs.

**Dependencies.** Python 3.11, PyBullet 3.2.7, NumPy, Matplotlib and scikit-learn (see `requirements.txt`).

## Author

Mizuki Matsuda. Part of my portfolio of coursework projects.
