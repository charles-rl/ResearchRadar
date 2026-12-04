# Idea placement: Current Research Proposal

- document: `docs/papers/Current_Research_Proposal.md`
- sha256: `ae3db032ea7ddcc3`
- chart: 120 documents, 21x21 grid, stress 0.15, distance correlation 0.617

This document is **not** part of the corpus and is **not** included in any objective, front, or ranking. It is projected through the stored vocabulary and scored at its own coordinate.

## Document

- 1996 words, 15435 characters after markdown/LaTeX stripping
- vocabulary match: 88.0% of its n-grams are known to the corpus vocabulary
- text distance to the corpus: mean 1.225 (percentile 6.7 of corpus documents), nearest 1.135 (percentile 20.0)
- at the edge of the chart: the trilateration hit its bound, so treat the coordinate as a direction rather than a position

## Position

- chart coordinate: **(+1.000, -0.531)**
- placement residual: 0.483 chart units (Spearman distance fit 0.505)
- leave-one-out position error on this corpus: median 0.401, p90 0.618 chart units (typical document spacing 1.008)

## In plain words

**Thinly supported corner of the map near a seam, with textual isolation rather than white space as its novelty evidence.**

- **Where it sits.** The local mixture is domain randomization · quadrupedal locomotion at 56%. The objectives put you near a seam but not on it: the shape of a single-field contribution with cross-field exposure.

- **What the novelty evidence is.** Novelty rests on the text distances, not on W. Mean distance to the corpus 1.225 (7% of corpus documents are further), nearest 1.135 (20%). In plain words: the document is more isolated than almost every paper in the corpus, so it is not a paraphrase of anything already on the map. 88% of its wording is corpus vocabulary, so the position is earned inside this map rather than imported from another field.

- **What the front says.** As a front candidate this position would not earn a slot: gap #1 (Archetype A) scores higher on P_boundary, W, G, S -- P_boundary 0.786 vs 0.487, W 0.929 vs 0.787, G 0.820 vs 0.000, S 0.890 vs 0.485. That compares positions on four axes; it does not say the work is weak, and most published papers are not front points either.

- **P_boundary 0.486** (58th) — border strength: 1 = a hard seam between literatures, 0 = inside one literature. For this document: you sit on a seam between literatures, and more than one clustering agrees the boundary is real.
- **W 0.787** (58th) — white space: band-pass on the distance to the nearest paper, so 0 can mean incremental or unsupported and 1 means the healthy window between them. For this document: middle distance to the nearest paper: the space is partly occupied.
- **G 0.000** (0th) — gradient: how fast the map's topics change around this point. For this document: the surrounding literature is uniform, so this area is saturated with similar work.
- **S 0.485** (35th) — support: how much corpus evidence sits nearby to build on. For this document: thin support: fewer papers to build on, so claims here rest on less prior art.

_Every sentence is selected from the artifact's own values by fixed thresholds; nothing is generated. Percentiles are shares of the evaluation grid, not of published papers._

## Objectives

| objective | value | percentile among 441 grid points |
| :--- | ---: | ---: |
| P_boundary | 0.487 | 58 |
| W | 0.787 | 58 |
| G | 0.000 | 0 |
| S | 0.485 | 35 |

- distance to the ideal corner (1,1,1,1): **1.255** (best map gap 0.309, grid median 1.196). If this point were a candidate it would rank 242 of 441 by that distance; it is not one.
- `W` plateau: 25.2% of the 441 grid points score the same `W` value, because the band-pass saturates between q60 and q85. A plateau score means the nearest document is at a healthy distance; it does not mean the position is unique.

## Region

| regime | share |
| :--- | ---: |
| sim-to-real gap · finite element | 0.247 |
| domain randomization · quadrupedal locomotion | 0.556 |
| average success rate · unseen objects | 0.032 |
| whole-body control · legged | 0.150 |
| robotic manipulation · tactile sensors | 0.015 |

- nearest-document distance d_nn = 0.160 (corpus quantiles q20 0.048, q60 0.085, q85 0.124, q98 0.294)
- persistent boundary views: k5_global 0.688, k8_global 0.345, k8_adaptive 0.550
- support: N_eff 59.3, d5 0.310, T3 0.084

## Nearest corpus documents

Two orderings, reported separately: the chart distorts text distance (stress 0.15, distance correlation 0.617), so the document nearest in the chart is not always the document nearest in words.

### Nearest in text (cosine similarity)

| text rank | chart rank | cos sim | chart d | regime | title |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 36 | 0.356 | 0.957 | sim-to-real gap · finite element | Sampling-Based System Identification with Active Exploration for Legged Robot Sim2Real Learning |
| 2 | 15 | 0.329 | 0.539 | domain randomization · quadrupedal locomotion | Towards bridging the gap: Systematic sim-to-real transfer for diverse legged robots |
| 3 | 45 | 0.314 | 1.063 | sim-to-real gap · finite element | Tendon Force Modeling for Sim2Real Transfer of Reinforcement Learning Policies for Tendon-Driven Robots |

### Nearest on the map (chart distance)

| chart rank | text rank | chart d | cos sim | regime | title |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 13 | 0.160 | 0.282 | domain randomization · quadrupedal locomotion | Actuator Reality Shaping for Zero-Shot Sim-to-Real Robot Learning |
| 2 | 62 | 0.211 | 0.249 | domain randomization · quadrupedal locomotion | Learning Impact-Rich Rotational Maneuvers via Centroidal Velocity Rewards and Sim-to-Real Techniques: A One-Leg Hopper Flip Case Study |
| 3 | 39 | 0.246 | 0.262 | domain randomization · quadrupedal locomotion | Learning End-to-End Control for Omnidirectional Aerial Motion on Overactuated Tilt-rotor Quadrotors |

### Full neighbour union

| chart d | cos sim | regime | title |
| ---: | ---: | :--- | :--- |
| 0.160 | 0.282 | domain randomization · quadrupedal locomotion | Actuator Reality Shaping for Zero-Shot Sim-to-Real Robot Learning |
| 0.211 | 0.249 | domain randomization · quadrupedal locomotion | Learning Impact-Rich Rotational Maneuvers via Centroidal Velocity Rewards and Sim-to-Real Techniques: A One-Leg Hopper Flip Case Study |
| 0.246 | 0.262 | domain randomization · quadrupedal locomotion | Learning End-to-End Control for Omnidirectional Aerial Motion on Overactuated Tilt-rotor Quadrotors |
| 0.291 | 0.313 | domain randomization · quadrupedal locomotion | Extending the Speed Limit of Quadrupedal Locomotion via Refined Actuator Modeling and Adaptive Command Scheduling |
| 0.310 | 0.258 | domain randomization · quadrupedal locomotion | Learning to Control Emulated Muscles in Real Robots: Towards Exploiting Bio-Inspired Actuator Morphology |
| 0.341 | 0.292 | domain randomization · quadrupedal locomotion | Learning Agile Quadrotor Flight in the Real World |
| 0.369 | 0.254 | domain randomization · quadrupedal locomotion | Rapid Locomotion via Reinforcement Learning |
| 0.435 | 0.261 | domain randomization · quadrupedal locomotion | The Surprising Effectiveness of Linear Models for Whole-Body Model-Predictive Control |

## Nearest discovery gaps

The idea has no gap rank: the front holds a finite set of discrete candidates ranked by d_ideal, and this document is not a candidate. The rows below are geometric neighbours, not a ranking. Where the document would fall if inserted:

- nearest on the map: gap #42 (0.379 chart units, its d_ideal 1.109) -- a projection neighbour.
- nearest in objectives: gap #33 (Delta 0.537 in P, W, G, S, its d_ideal 0.807) -- the actually similar proposal, which the 2-D projection cannot express.
- if inserted by d_ideal: #44 of 44 (hypothetical: insertion is arithmetic, not front membership).
- front membership: no. Gap #1 scores at least as high on all four objectives, so it dominates the document regardless of its d_ideal.

| gap | x | y | d_ideal | archetype | distance |
| ---: | ---: | ---: | ---: | :--- | ---: |
| #42 | +0.70 | -0.30 | 1.109 | Archetype J | 0.379 |
| #34 | +0.70 | -0.20 | 0.870 | Archetype J | 0.447 |
| #36 | +0.60 | -0.30 | 0.888 | Archetype J | 0.462 |

## Terms

- vocabulary the corpus barely covers (df <= 3): `parameter-identification`, `identifiability-driven`, `anisotropic`, `identifiability`, `unidentifiable`, `high-confidence`, `dynamics-identification`, `trajectory-prediction-based`, `simulationinitialized`, `system-identification`, `confidenceprediction`, `distribution-matching`, `reparameterization`, `re-identification`, `isotropic`
- what the map says dominates this location: `representation`, `simulation-to-reality`, `simulation-generated`, `simulation-to-real`, `reinforcement-learning`, `parameterized`, `position-controlled`, `simulation-trained`, `specific`, `simulationtrained`, `generalization`, `randomized`

## Caveats

- Placed on the chart border; the best-fitting point is outside the evaluated domain, so the grid objectives are read at the edge.
- Placement residual is larger than the calibration's own error (0.483 chart units).
