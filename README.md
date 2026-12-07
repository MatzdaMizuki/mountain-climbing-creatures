# Evolving Mountain-Climbing Virtual Creatures

A genetic algorithm that evolves jointed virtual creatures to climb a mountain in a physics simulation, plus two "world-model" extensions (a closed-loop controller and a learned surrogate model). Both extensions are reported honestly: **neither beat the baseline**, and the write-up says why.

*University of London (Goldsmiths) BSc Computer Science, CM3020 Artificial Intelligence, Coursework Part B.*

## In plain language

Nature produced animals that can walk, swim and climb without anyone designing them, through **evolution**: bodies that work a little better get to pass on their "recipe" (DNA), with small random changes. A **genetic algorithm** copies that process on a computer.

In this project the creatures are simulated robots made of boxes joined by motors. Each creature has a list of numbers (its genome) that decides its body shape and how its motors move. I start with random creatures, let them try to climb a virtual mountain, keep the best ones, combine and slightly change their genomes, and repeat for 15 generations. Nobody tells the creatures how to climb. The climbing styles come out of the repeated selection.

Short glossary for readers who don't know the field:

| Term | Meaning here |
|---|---|
| Genome / gene | The list of numbers that describes one creature. Each gene adds one body part and its motor settings. |
| Fitness | The score of a creature. Here it is how far it gets up the mountain. |
| Generation | One round of "score everyone, pick the best, breed the next group". |
| Mutation | A small random change to a genome. |
| Crossover | Mixing the genomes of two parents to make a child. |
| Elitism | Copying the best creature unchanged into the next generation so progress is not lost. |
| Open-loop vs closed-loop | Open-loop motors move on a fixed rhythm. Closed-loop motors react to what the creature senses. |
| Surrogate model | A small neural network trained to predict the score, so the slow physics simulation can be skipped. |

## What I learned

- **How a genetic algorithm actually works**, by building every part: genome encoding, selection, crossover, mutation and elitism.
- **Designing a score that cannot be cheated.** My first idea, rewarding height, would favour creatures that jump. Measuring horizontal progress towards the peak fixed that. A badly designed score gets exploited, which is the same problem as reward design in reinforcement learning.
- **Running a fair experiment.** Change one setting at a time, use several random seeds, and report the spread, not only the best run. With 4 seeds these are trends, not proof.
- **Honest negative results are normal.** Neither extension beat the baseline. I now know how to find out why (for example, the surrogate's rank correlation was only 0.14).
- **How to read the evidence.** A model that predicts nothing on cross-validation is weak evidence of anything, and a stronger independent model failing the same way points to a noisy task, not a weak model.
- **Practical skills:** headless physics simulation with PyBullet, seeding random generators for reproducibility, unit-testing numerical code, and building results tables and figures from raw logs.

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

## What is mine and what is provided

This project builds on a **case study taught in the course** (University of London CM3020, lecturer Matthew Yee-King). That code is included so that everything runs, and every file says at the top whether it is provided or mine. In files that mix both, inline comments mark the parts: `[COURSE CODE]`, `[ADAPTED FROM COURSE CODE]` and `[MY CODE]`.

| File | Status | What it does |
|---|---|---|
| `genome.py`, `population.py`, `simulation.py`, `ga.py` | **Provided** (course case study) | Genome encoding and operators, population and selection, flat-ground physics, the baseline GA |
| `playback_test.py`, `test_*.py` | **Provided** (course case study) | GUI replay and the 55 unit tests of the modules above |
| `src/shapes/gaussian_pyramid.*` | **Provided** (course) | The mountain mesh |
| `creature.py` | **Mixed** | The `Creature` class is the course's. The climbing fitness (`update_climb`, `get_mountain_fitness`, `get_height_climbed`) is mine |
| `mountain_simulation.py` | **Mine**, arena set-up adapted from the course | Headless mountain arena, climbing evaluation and the world-aware controller |
| `mountain_ga.py` | **Mine**, adapted from the course `ga.py` | The climbing GA with parameter sweeps, encoding modes and logging |
| `run_experiments.py`, `plots.py` | **Mine** | Run the whole experiment matrix, draw the figures |
| `surrogate.py`, `surrogate_ga.py`, `make_surrogate_figure.py` | **Mine** | The learned surrogate model (Extension 2) |
| `cw_mountain_playback.py` | **Mine**, arena set-up adapted from the course | GUI replay of a champion on the mountain |
| `champions/`, `results/`, `figures/` | **Mine** (output of my runs) | Best genomes, raw results, README figures |

**Where to start reading:** `creature.py` (the climbing fitness, about 40 lines), then `mountain_simulation.py`, then `mountain_ga.py`.

## Run it

```bash
python3.11 -m venv env && source env/bin/activate
pip install -r requirements.txt

# 1. Unit tests (55 tests, a few seconds)
python -m unittest test_genome test_creature test_population test_simulation test_ga

# 2. A short climbing run (a few seconds)
python -c "from mountain_ga import run_ga; print(run_ga({'pop_size': 8, 'generations': 3}, verbose=False)['best'])"

# 3. The full experiment matrix (about 30 minutes) and the figures
python run_experiments.py && python plots.py

# 4. Watch a champion climb (opens the PyBullet window)
python cw_mountain_playback.py champions/champion_pop30.csv
```

I checked steps 1 and 2 on Python 3.13 with PyBullet 3.2.7. On Apple Silicon, PyBullet may need to be built from source (see its install notes).

**Not included:** my written coursework report and the video, which were prepared for marking. This README is the public version of that report.

## Author

Mizuki Matsuda. Part of my portfolio of coursework projects.
