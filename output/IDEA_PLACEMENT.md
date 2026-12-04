# Idea placement: Current Research Proposal

- document: `docs/papers/Current_Research_Proposal.md`
- sha256: `ae3db032ea7ddcc3`
- chart: 100 documents, 21x21 grid, stress 0.15, distance correlation 0.567

This document is **not** part of the corpus and is **not** included in any objective, front, or ranking. It is projected through the stored vocabulary and scored at its own coordinate.

## Document

- 1996 words, 15435 characters after markdown/LaTeX stripping
- vocabulary match: 85.7% of its n-grams are known to the corpus vocabulary
- text distance to the corpus: mean 1.232 (percentile 4.0 of corpus documents), nearest 1.186 (percentile 3.0)
- at the edge of the chart: the trilateration hit its bound, so treat the coordinate as a direction rather than a position

## Position

- chart coordinate: **(-1.000, -0.659)**
- placement residual: 0.502 chart units (Spearman distance fit 0.382)
- leave-one-out position error on this corpus: median 0.417, p90 0.609 chart units (typical document spacing 0.993)

## In plain words

**Thinly supported corner of the map inside a single field, with textual isolation rather than white space as its novelty evidence.**

- **Where it sits.** The local mixture is whole-body control · real world at 55%. The objectives put you inside a single literature, so the contribution has to be read as depth in that field rather than a bridge between two.

- **What the novelty evidence is.** Novelty rests on the text distances, not on W. Mean distance to the corpus 1.232 (4% of corpus documents are further), nearest 1.186 (3%). In plain words: the document is more isolated than almost every paper in the corpus, so it is not a paraphrase of anything already on the map. 86% of its wording is corpus vocabulary, so the position is earned inside this map rather than imported from another field.

- **What the front says.** As a front candidate this position would not earn a slot: gap #1 (Archetype A) scores higher on P_boundary, W, G, S -- P_boundary 0.701 vs 0.172, W 1.000 vs 0.733, G 0.930 vs 0.000, S 0.833 vs 0.264. That compares positions on four axes; it does not say the work is weak, and most published papers are not front points either.

- **P_boundary 0.172** (30th) — border strength: 1 = a hard seam between literatures, 0 = inside one literature. For this document: there is a boundary near you but you are not on it, and the clusterings disagree about where it runs.
- **W 0.733** (59th) — white space: band-pass on the distance to the nearest paper, so 0 can mean incremental or unsupported and 1 means the healthy window between them. For this document: middle distance to the nearest paper: the space is partly occupied.
- **G 0.000** (0th) — gradient: how fast the map's topics change around this point. For this document: the surrounding literature is uniform, so this area is saturated with similar work.
- **S 0.264** (20th) — support: how much corpus evidence sits nearby to build on. For this document: thin support: fewer papers to build on, so claims here rest on less prior art.

_Every sentence is selected from the artifact's own values by fixed thresholds; nothing is generated. Percentiles are shares of the evaluation grid, not of published papers._

## Objectives

| objective | value | percentile among 441 grid points |
| :--- | ---: | ---: |
| P_boundary | 0.172 | 30 |
| W | 0.733 | 59 |
| G | 0.000 | 0 |
| S | 0.264 | 20 |

- distance to the ideal corner (1,1,1,1): **1.516** (best map gap 0.350, grid median 1.273). If this point were a candidate it would rank 350 of 441 by that distance; it is not one.
- `W` plateau: 25.2% of the 441 grid points score the same `W` value, because the band-pass saturates between q60 and q85. A plateau score means the nearest document is at a healthy distance; it does not mean the position is unique.

## Region

| regime | share |
| :--- | ---: |
| human demonstrations · physical interactions | 0.058 |
| zero-shot sim-to-real transfer · deep reinforcement | 0.178 |
| whole-body control · real world | 0.554 |
| offline · models | 0.017 |
| dexterous manipulation · unseen objects | 0.194 |

- nearest-document distance d_nn = 0.186 (corpus quantiles q20 0.054, q60 0.094, q85 0.136, q98 0.325)
- persistent boundary views: k5_global 0.613, k8_global 0.250, k8_adaptive 0.084
- support: N_eff 46.8, d5 0.378, T3 0.106

## Nearest corpus documents

Two orderings, reported separately: the chart distorts text distance (stress 0.15, distance correlation 0.567), so the document nearest in the chart is not always the document nearest in words.

### Nearest in text (cosine similarity)

| text rank | chart rank | cos sim | chart d | regime | title |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 19 | 0.297 | 0.748 | whole-body control · real world | Closing the Reality Gap: Zero-Shot Sim-to-Real Deployment for Dexterous Force-Based Grasping and Manipulation |
| 2 | 9 | 0.294 | 0.498 | whole-body control · real world | Actuator Reality Shaping for Zero-Shot Sim-to-Real Robot Learning |
| 3 | 27 | 0.285 | 0.923 | whole-body control · real world | Learning Reactive Dexterous Grasping via Hierarchical Task-Space RL Planning and Joint-Space QP Control |

### Nearest on the map (chart distance)

| chart rank | text rank | chart d | cos sim | regime | title |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 8 | 0.186 | 0.274 | whole-body control · real world | MLM: Learning Multi-task Loco-Manipulation Whole-Body Control for Quadruped Robot with Arm |
| 2 | 86 | 0.239 | 0.217 | whole-body control · real world | BeyondContact: A Reinforcement Learning Framework for Airflow-Based Non-Contact Manipulation |
| 3 | 53 | 0.321 | 0.241 | whole-body control · real world | Getting the Ball Rolling: Learning a Dexterous Policy for a Biomimetic Tendon-Driven Hand with Rolling Contact Joints |

### Full neighbour union

| chart d | cos sim | regime | title |
| ---: | ---: | :--- | :--- |
| 0.186 | 0.274 | whole-body control · real world | MLM: Learning Multi-task Loco-Manipulation Whole-Body Control for Quadruped Robot with Arm |
| 0.239 | 0.217 | whole-body control · real world | BeyondContact: A Reinforcement Learning Framework for Airflow-Based Non-Contact Manipulation |
| 0.321 | 0.241 | whole-body control · real world | Getting the Ball Rolling: Learning a Dexterous Policy for a Biomimetic Tendon-Driven Hand with Rolling Contact Joints |
| 0.350 | 0.254 | whole-body control · real world | ORCA: An Open-Source, Reliable, Cost-Effective, Anthropomorphic Robotic Hand for Uninterrupted Dexterous Task Learning |
| 0.378 | 0.257 | whole-body control · real world | Data-Driven Optimization of Tactile Sensor Configurations for Efficient Dexterous Manipulation |
| 0.388 | 0.219 | whole-body control · real world | Learning In-Hand Translation Using Tactile Skin With Shear and Normal Force Sensing |
| 0.422 | 0.180 | whole-body control · real world | Autonomous Droplet Navigation via Model-Based Reinforcement Learning: Zero-Shot Transfer and Emergent Dynamics |
| 0.449 | 0.239 | whole-body control · real world | A low-cost and lightweight 6 DoF bimanual arm for dynamic and contact-rich manipulation |

## Nearest discovery gaps

The idea has no gap rank: the front holds a finite set of discrete candidates ranked by d_ideal, and this document is not a candidate. The rows below are geometric neighbours, not a ranking. Where the document would fall if inserted:

- nearest on the map: gap #24 (0.476 chart units, its d_ideal 0.806) -- a projection neighbour.
- nearest in objectives: gap #28 (Delta 0.868 in P, W, G, S, its d_ideal 0.939) -- the actually similar proposal, which the 2-D projection cannot express.
- if inserted by d_ideal: #33 of 33 (hypothetical: insertion is arithmetic, not front membership).
- front membership: no. Gap #1 scores at least as high on all four objectives, so it dominates the document regardless of its d_ideal.

| gap | x | y | d_ideal | archetype | distance |
| ---: | ---: | ---: | ---: | :--- | ---: |
| #24 | -0.60 | -0.40 | 0.806 | Archetype G | 0.476 |
| #25 | -0.60 | -0.30 | 0.811 | Archetype G | 0.537 |
| #28 | -0.60 | -0.20 | 0.939 | Archetype G | 0.609 |

## Terms

- vocabulary the corpus barely covers (df <= 3): `anisotropic`, `identifiability`, `high-confidence`, `domain-randomization`, `model-identification`, `configuration-invariant`, `permutation-invariant`, `misidentification`, `reinforcementlearning-based`, `forward-backward`, `locomotion-to-manipulation`, `representation-learning`, `domain-randomize`, `isotropic`, `cross-morphology`
- what the map says dominates this location: `representation`, `simulation-to-reality`, `reinforcement-learning`, `manipulation-centric`, `demonstration-based`, `loco-manipulation`, `observation`, `simulation-specific`, `simulation-trained`, `simulation-to-real`, `orientation`, `reconfiguration`

## Caveats

- Placed on the chart border; the best-fitting point is outside the evaluated domain, so the grid objectives are read at the edge.
- Placement residual is larger than the calibration's own error (0.502 chart units).
