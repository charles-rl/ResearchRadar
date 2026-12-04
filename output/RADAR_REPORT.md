# ResearchRadar — Supported Knowledge Gaps in Robot Learning

Automated Knowledge Manifold Optimization (KMO) over a 120-document corpus spanning conflicting robotics regimes: sim-to-real gap · finite element, domain randomization · quadrupedal locomotion, average success rate · unseen objects, whole-body control · legged, robotic manipulation · tactile sensors. The corpus is founded on user-curated seeding papers and expanded by a recency-bounded arXiv harvest.

Method: Obayashi et al. (2026), *Knowledge Manifold Optimization*. Corpus `120` documents (0 seeding + 120 harvested; robotic manipulation · tactile sensors 19, sim-to-real gap · finite element 28, domain randomization · quadrupedal locomotion 26, whole-body control · legged 23, average success rate · unseen objects 24), represented as within-word character 4-7-gram TF-IDF (paper Sec. 5.2); no language model participates in any objective (120 documents on the chart).

All novelty statements are **relative to this corpus** and are not claims of global scientific novelty.

## 1. Knowledge Manifold

| Quantity | Value |
| --- | --- |
| Chart | Ω = [−1, 1]², fixed |
| Documents | 120 |
| Corpus composition | 0 seeding papers (`doc 1`-`doc 0`) + 120 harvested (robotic manipulation · tactile sensors 19, sim-to-real gap · finite element 28, domain randomization · quadrupedal locomotion 26, whole-body control · legged 23, average success rate · unseen objects 24) |
| Harvest window | arXiv `submittedDate` from 2020 (= earliest seed year minus the offset, floored by the lookback limit) |
| Gauge-fixing anchors | 9 (8 perimeter + 1 central) |
| Stress minimization | metric stress 0.15, Spearman(distance) 0.6167 |
| Evaluation grid | 21 × 21 = 441 candidates |
| SPH bandwidth h (global) | 0.96 |
| Adaptive neighbourhood | 8 nearest documents |
| White-space quantiles (this corpus) | q20 0.0479, q60 0.0854, q85 0.1237, q98 0.2939 |
| White-space quantiles (paper) | q20 0.0517, q60 0.1000, q85 0.1376, q98 0.2000 |

The band-pass window for `W` is recomputed on this corpus's own nearest-document distances (`use_empirical_quantiles: true`), because the paper's quantiles belong to its aerodynamic corpus at a different map scale. The paper's values are retained here as the documented reference.

## 2. Practical Pareto front

Exact pairwise dominance over all 441 candidates gives **46 non-dominated** points; requiring `W(x) > 0.0` (Eq. 25) leaves the **43 practical gaps** below, ranked by Euclidean distance to the ideal corner (1, 1, 1, 1). Points on the chart's outer edge stay in the front but are interpreted cautiously (Sec. 4.5).

| Rank | x | y | P_boundary | W | G | S | d_ideal | Archetype | N_eff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | -0.30 | -0.40 | 0.786 | 0.929 | 0.820 | 0.890 | 0.3086 | Archetype A | 64.0 |
| 2 | -0.30 | -0.30 | 0.711 | 0.937 | 0.987 | 0.810 | 0.3518 | Archetype A | 62.8 |
| 3 | -0.40 | -0.30 | 0.673 | 1.000 | 0.800 | 0.855 | 0.4096 | Archetype A | 63.2 |
| 4 | +0.00 | +0.50 | 0.811 | 1.000 | 0.869 | 0.653 | 0.4165 | Archetype B | 59.3 |
| 5 | +0.20 | +0.30 | 0.729 | 1.000 | 1.000 | 0.665 | 0.4312 | Archetype B | 60.5 |
| 6 | -0.20 | +0.30 | 0.639 | 1.000 | 1.000 | 0.762 | 0.4326 | Archetype C | 62.2 |
| 7 | -0.40 | -0.40 | 0.722 | 1.000 | 0.672 | 0.924 | 0.4367 | Archetype A | 63.5 |
| 8 | -0.20 | -0.30 | 0.736 | 1.000 | 1.000 | 0.644 | 0.4433 | Archetype A | 61.7 |
| 9 | -0.20 | -0.50 | 0.674 | 1.000 | 0.722 | 0.881 | 0.4444 | Archetype D | 64.7 |
| 10 | -0.10 | -0.50 | 0.611 | 1.000 | 0.782 | 0.942 | 0.4498 | Archetype D | 64.3 |
| 11 | +0.20 | -0.20 | 0.527 | 1.000 | 1.000 | 0.871 | 0.4905 | Archetype E | 63.5 |
| 12 | +0.10 | +0.60 | 0.846 | 0.993 | 0.628 | 0.713 | 0.4947 | Archetype F | 59.5 |
| 13 | +0.20 | +0.40 | 0.786 | 0.620 | 0.842 | 0.820 | 0.4980 | Archetype G | 61.5 |
| 14 | -0.40 | +0.20 | 0.573 | 0.813 | 0.826 | 0.864 | 0.5161 | Archetype C | 62.4 |
| 15 | +0.10 | +0.30 | 0.740 | 1.000 | 1.000 | 0.551 | 0.5188 | Archetype B | 59.0 |
| 16 | +0.00 | +0.40 | 0.786 | 0.885 | 1.000 | 0.531 | 0.5286 | Archetype B | 59.0 |
| 17 | +0.20 | +0.60 | 0.887 | 0.891 | 0.552 | 0.762 | 0.5312 | Archetype G | 59.9 |
| 18 | +0.40 | +0.00 | 0.496 | 0.931 | 0.825 | 0.913 | 0.5448 | Archetype H | 62.7 |
| 19 | +0.40 | +0.50 | 0.737 | 1.000 | 0.498 | 0.825 | 0.5933 | Archetype G | 60.3 |
| 20 | +0.30 | +0.60 | 0.886 | 1.000 | 0.474 | 0.725 | 0.6042 | Archetype G | 59.8 |
| 21 | +0.30 | -0.30 | 0.487 | 0.874 | 0.680 | 0.970 | 0.6181 | Archetype E | 67.3 |
| 22 | +0.20 | -0.30 | 0.402 | 1.000 | 0.854 | 0.923 | 0.6205 | Archetype E | 65.9 |
| 23 | +0.10 | +0.70 | 0.894 | 0.948 | 0.501 | 0.622 | 0.6370 | Archetype F | 58.0 |
| 24 | -0.40 | -0.60 | 0.797 | 0.748 | 0.446 | 0.893 | 0.6505 | Archetype I | 62.2 |
| 25 | -0.20 | -0.70 | 0.673 | 0.982 | 0.434 | 0.924 | 0.6588 | Archetype D | 62.5 |
| 26 | -0.30 | +0.30 | 0.596 | 0.514 | 0.887 | 0.836 | 0.6627 | Archetype C | 63.3 |
| 27 | +0.40 | -0.20 | 0.555 | 0.673 | 0.622 | 0.942 | 0.6716 | Archetype H | 66.8 |
| 28 | -0.10 | -0.40 | 0.648 | 0.449 | 0.996 | 0.833 | 0.6746 | Archetype A | 63.4 |
| 29 | +0.40 | -0.30 | 0.506 | 1.000 | 0.527 | 0.949 | 0.6856 | Archetype H | 67.5 |
| 30 | +0.10 | +0.50 | 0.850 | 0.401 | 0.780 | 0.687 | 0.7268 | Archetype B | 60.5 |
| 31 | +0.60 | -0.10 | 0.507 | 1.000 | 0.423 | 1.000 | 0.7592 | Archetype H | 63.8 |
| 32 | +0.50 | -0.30 | 0.536 | 0.913 | 0.401 | 1.000 | 0.7625 | Archetype H | 66.6 |
| 33 | -0.40 | -0.80 | 0.777 | 1.000 | 0.253 | 0.792 | 0.8073 | Archetype I | 60.0 |
| 34 | +0.70 | -0.20 | 0.542 | 1.000 | 0.260 | 0.977 | 0.8700 | Archetype J | 63.1 |
| 35 | +0.20 | +0.50 | 0.869 | 0.260 | 0.685 | 0.687 | 0.8733 | Archetype G | 61.1 |
| 36 | +0.60 | -0.30 | 0.544 | 0.710 | 0.296 | 0.969 | 0.8877 | Archetype J | 65.1 |
| 37 | +0.50 | -0.10 | 0.546 | 0.363 | 0.557 | 0.972 | 0.8996 | Archetype H | 65.0 |
| 38 | +0.30 | -0.10 | 0.512 | 0.250 | 0.922 | 0.879 | 0.9060 | Archetype H | 63.8 |
| 39 | -0.30 | -0.60 | 0.678 | 0.310 | 0.507 | 0.960 | 0.9076 | Archetype I | 63.4 |
| 40 | -0.30 | +0.20 | 0.671 | 0.201 | 1.000 | 0.694 | 0.9161 | Archetype C | 61.9 |
| 41 | +0.10 | +0.40 | 0.796 | 0.094 | 0.959 | 0.706 | 0.9747 | Archetype B | 60.6 |
| 42 | +0.70 | -0.30 | 0.550 | 0.366 | 0.209 | 0.985 | 1.1093 | Archetype J | 63.5 |
| 43 | +0.10 | -0.50 | 0.022 | 0.505 | 0.687 | 0.972 | 1.1404 | Archetype E | 65.4 |

## 3. Discovery archetypes

Per Sec. 4.7 the front is a structured set, not a ranked list: nearby points represent the same opportunity. Single-linkage grouping at radius `0.35` yields 10 archetypes.

| Archetype | Points | Representative | Objectives | d_ideal |
| --- | --- | --- | --- | --- |
| Archetype A | 6 | (-0.30, -0.40) | P_boundary 0.79, W 0.93, G 0.82, S 0.89 | 0.3086 |
| Archetype B | 6 | (+0.00, +0.50) | P_boundary 0.81, W 1.00, G 0.87, S 0.65 | 0.4165 |
| Archetype C | 4 | (-0.20, +0.30) | P_boundary 0.64, W 1.00, G 1.00, S 0.76 | 0.4326 |
| Archetype D | 3 | (-0.20, -0.50) | P_boundary 0.67, W 1.00, G 0.72, S 0.88 | 0.4444 |
| Archetype E | 4 | (+0.20, -0.20) | P_boundary 0.53, W 1.00, G 1.00, S 0.87 | 0.4905 |
| Archetype F | 2 | (+0.10, +0.60) | P_boundary 0.85, W 0.99, G 0.63, S 0.71 | 0.4947 |
| Archetype G | 5 | (+0.20, +0.40) | P_boundary 0.79, W 0.62, G 0.84, S 0.82 | 0.4980 |
| Archetype H | 7 | (+0.40, +0.00) | P_boundary 0.50, W 0.93, G 0.83, S 0.91 | 0.5448 |
| Archetype I | 3 | (-0.40, -0.60) | P_boundary 0.80, W 0.75, G 0.45, S 0.89 | 0.6505 |
| Archetype J | 3 | (+0.70, -0.20) | P_boundary 0.54, W 1.00, G 0.26, S 0.98 | 0.8700 |

## 4. Deep dive: top 3 Pareto archetypes

### Archetype A — gap #1 at (-0.30, -0.40)

**6** points in this archetype. Objectives: **P_boundary 0.786**, **W 0.929**, **G 0.820**, **S 0.890**; distance to ideal `0.3086`.

Eq. 6 regime mixture over the **named corpus regions** (the map colours), global and adaptive weights:

| Corpus region | global | adaptive |
| --- | --- | --- |
| sim-to-real gap · finite element | 0.074 | 0.000 |
| domain randomization · quadrupedal locomotion | 0.153 | 0.000 |
| average success rate · unseen objects | 0.324 | 0.087 |
| whole-body control · legged | 0.406 | 0.913 |
| robotic manipulation · tactile sensors | 0.044 | 0.000 |

Eq. 6 cluster mixture at the two resolutions the boundary objective is computed from (Sec. 3.2). Cluster `c` at K=5 is unrelated to cluster `c` at K=8, so the two blocks are never read across:

##### K=5 Discovery level

| Cluster | Documents | global |
| --- | --- | --- |
| K5·1 locomotion · omnidirectional | 10 | 0.043 |
| K5·2 controller · legged | 4 | 0.012 |
| K5·3 trained simulation · actuator | 56 | 0.486 |
| K5·4 finite element · soft | 12 | 0.023 |
| K5·5 average success rate · robotic manipulation | 38 | 0.435 |

##### K=8 Reference level

| Cluster | Documents | global | adaptive |
| --- | --- | --- | --- |
| K8·1 Region 7 | 1 | 0.000 | 0.000 |
| K8·2 bipedal locomotion · deep reinforcement | 25 | 0.056 | 0.000 |
| K8·3 whole-body control · legged manipulators | 30 | 0.335 | 0.412 |
| K8·4 object · video | 6 | 0.093 | 0.018 |
| K8·5 soft continuum · design | 6 | 0.005 | 0.000 |
| K8·6 tactile sensors · real-world scenarios | 14 | 0.151 | 0.156 |
| K8·7 Region 8 | 1 | 0.011 | 0.000 |
| K8·8 domain randomization · exploration | 37 | 0.348 | 0.413 |


Mixture entropy `H = 0.614`; effective contributing documents `N_eff = 64.0`; top-3 weight concentration `T3 = 0.078`; 5th-neighbour distance `d5 = 0.237`; relative uncertainty `u = 0.5001` (RBF surrogate; Matern `0.4822`).

##### Top 5 contributing anchor papers

| Document | Weight | Regime | Year | Origin | Title |
| --- | --- | --- | --- | --- | --- |
| `doc 30` | 0.0262 | whole-body control · legged | 2026 | harvested | Sumo: Dynamic and Generalizable Whole-Body Loco-Manipulation |
| `doc 18` | 0.0261 | whole-body control · legged | 2026 | harvested | CALM: Current Aligned Link Manipulation for Single Arm Oversized Object Lifting |
| `doc 53` | 0.0254 | whole-body control · legged | 2026 | harvested | A Minimalist Retargeting-Guided Reinforcement Learning Recipe for Dexterous Manipulation |
| `doc 86` | 0.0243 | average success rate · unseen objects | 2025 | harvested | Sim-to-Real Reinforcement Learning for Vision-Based Dexterous Manipulation on Humanoids |
| `doc 6` | 0.0241 | whole-body control · legged | 2024 | harvested | Visual Whole-Body Control for Legged Loco-Manipulation |

**L2 theme lens:** `representation` (df=115), `simulation-to-reality` (df=10), `simulation-generated` (df=2), `simulation-to-real` (df=6), `simulation-trained` (df=10), `generalization` (df=82), `generalize` (df=74), `simulation-privileged` (df=2), `reinforcement-learning` (df=5), `simulationtrained` (df=4), `manipulation-centric` (df=3), `loco-manipulation` (df=16)

**L1 concentration lens:** *(none)*

Terms present in **both** lenses (strongest evidence): *(none)*

### Archetype B — gap #4 at (+0.00, +0.50)

**6** points in this archetype. Objectives: **P_boundary 0.811**, **W 1.000**, **G 0.869**, **S 0.653**; distance to ideal `0.4165`.

Eq. 6 regime mixture over the **named corpus regions** (the map colours), global and adaptive weights:

| Corpus region | global | adaptive |
| --- | --- | --- |
| sim-to-real gap · finite element | 0.425 | 0.747 |
| domain randomization · quadrupedal locomotion | 0.075 | 0.000 |
| average success rate · unseen objects | 0.147 | 0.000 |
| whole-body control · legged | 0.024 | 0.000 |
| robotic manipulation · tactile sensors | 0.330 | 0.253 |

Eq. 6 cluster mixture at the two resolutions the boundary objective is computed from (Sec. 3.2). Cluster `c` at K=5 is unrelated to cluster `c` at K=8, so the two blocks are never read across:

##### K=5 Discovery level

| Cluster | Documents | global |
| --- | --- | --- |
| K5·1 locomotion · omnidirectional | 10 | 0.023 |
| K5·2 controller · legged | 4 | 0.011 |
| K5·3 trained simulation · actuator | 56 | 0.517 |
| K5·4 finite element · soft | 12 | 0.191 |
| K5·5 average success rate · robotic manipulation | 38 | 0.259 |

##### K=8 Reference level

| Cluster | Documents | global | adaptive |
| --- | --- | --- | --- |
| K8·1 Region 7 | 1 | 0.017 | 0.000 |
| K8·2 bipedal locomotion · deep reinforcement | 25 | 0.211 | 0.199 |
| K8·3 whole-body control · legged manipulators | 30 | 0.097 | 0.000 |
| K8·4 object · video | 6 | 0.030 | 0.000 |
| K8·5 soft continuum · design | 6 | 0.123 | 0.546 |
| K8·6 tactile sensors · real-world scenarios | 14 | 0.118 | 0.000 |
| K8·7 Region 8 | 1 | 0.000 | 0.000 |
| K8·8 domain randomization · exploration | 37 | 0.405 | 0.255 |


Mixture entropy `H = 0.710`; effective contributing documents `N_eff = 59.3`; top-3 weight concentration `T3 = 0.084`; 5th-neighbour distance `d5 = 0.224`; relative uncertainty `u = 0.5005` (RBF surrogate; Matern `0.4823`).

##### Top 5 contributing anchor papers

| Document | Weight | Regime | Year | Origin | Title |
| --- | --- | --- | --- | --- | --- |
| `doc 88` | 0.0286 | sim-to-real gap · finite element | 2026 | harvested | Generalized Task-Driven Design of Soft Robots via Reduced-Order FEM-based Surrogate Modeling |
| `doc 95` | 0.0276 | sim-to-real gap · finite element | 2022 | harvested | Soft Robots Learn to Crawl: Jointly Optimizing Design and Control with Sim-to-Real Transfer |
| `doc 51` | 0.0273 | robotic manipulation · tactile sensors | 2022 | harvested | Analysis of Randomization Effects on Sim2Real Transfer in Reinforcement Learning for Robotic Manipulation Tasks |
| `doc 26` | 0.0270 | robotic manipulation · tactile sensors | 2026 | harvested | SOFTMAP: Sim2Real Soft Robot Forward Modeling via Topological Mesh Alignment and Physics Prior |
| `doc 1` | 0.0262 | robotic manipulation · tactile sensors | 2024 | harvested | ASID: Active Exploration for System Identification in Robotic Manipulation |

**L2 theme lens:** `representation` (df=115), `simulation-to-reality` (df=10), `simulation-generated` (df=2), `simulation-to-real` (df=6), `simulation-trained` (df=10), `simulationtrained` (df=4), `simulation-based` (df=13), `generalization` (df=82), `transformer` (df=64), `specific` (df=105), `parameterized` (df=43), `simulation-driven` (df=2)

**L1 concentration lens:** *(none)*

Terms present in **both** lenses (strongest evidence): *(none)*

### Archetype C — gap #6 at (-0.20, +0.30)

**4** points in this archetype. Objectives: **P_boundary 0.639**, **W 1.000**, **G 1.000**, **S 0.762**; distance to ideal `0.4326`.

Eq. 6 regime mixture over the **named corpus regions** (the map colours), global and adaptive weights:

| Corpus region | global | adaptive |
| --- | --- | --- |
| sim-to-real gap · finite element | 0.273 | 0.015 |
| domain randomization · quadrupedal locomotion | 0.075 | 0.000 |
| average success rate · unseen objects | 0.282 | 0.249 |
| whole-body control · legged | 0.058 | 0.000 |
| robotic manipulation · tactile sensors | 0.313 | 0.736 |

Eq. 6 cluster mixture at the two resolutions the boundary objective is computed from (Sec. 3.2). Cluster `c` at K=5 is unrelated to cluster `c` at K=8, so the two blocks are never read across:

##### K=5 Discovery level

| Cluster | Documents | global |
| --- | --- | --- |
| K5·1 locomotion · omnidirectional | 10 | 0.015 |
| K5·2 controller · legged | 4 | 0.005 |
| K5·3 trained simulation · actuator | 56 | 0.457 |
| K5·4 finite element · soft | 12 | 0.117 |
| K5·5 average success rate · robotic manipulation | 38 | 0.405 |

##### K=8 Reference level

| Cluster | Documents | global | adaptive |
| --- | --- | --- | --- |
| K8·1 Region 7 | 1 | 0.010 | 0.000 |
| K8·2 bipedal locomotion · deep reinforcement | 25 | 0.121 | 0.000 |
| K8·3 whole-body control · legged manipulators | 30 | 0.111 | 0.000 |
| K8·4 object · video | 6 | 0.062 | 0.000 |
| K8·5 soft continuum · design | 6 | 0.067 | 0.000 |
| K8·6 tactile sensors · real-world scenarios | 14 | 0.178 | 0.244 |
| K8·7 Region 8 | 1 | 0.000 | 0.000 |
| K8·8 domain randomization · exploration | 37 | 0.452 | 0.755 |


Mixture entropy `H = 0.662`; effective contributing documents `N_eff = 62.2`; top-3 weight concentration `T3 = 0.084`; 5th-neighbour distance `d5 = 0.225`; relative uncertainty `u = 0.5005` (RBF surrogate; Matern `0.4826`).

##### Top 5 contributing anchor papers

| Document | Weight | Regime | Year | Origin | Title |
| --- | --- | --- | --- | --- | --- |
| `doc 51` | 0.0286 | robotic manipulation · tactile sensors | 2022 | harvested | Analysis of Randomization Effects on Sim2Real Transfer in Reinforcement Learning for Robotic Manipulation Tasks |
| `doc 17` | 0.0279 | average success rate · unseen objects | 2023 | harvested | Bi-Manual Block Assembly via Sim-to-Real Reinforcement Learning |
| `doc 32` | 0.0277 | robotic manipulation · tactile sensors | 2020 | harvested | Point Cloud Based Reinforcement Learning for Sim-to-Real and Partial Observability in Visual Navigation |
| `doc 1` | 0.0262 | robotic manipulation · tactile sensors | 2024 | harvested | ASID: Active Exploration for System Identification in Robotic Manipulation |
| `doc 33` | 0.0261 | robotic manipulation · tactile sensors | 2024 | harvested | Dynamics as Prompts: In-Context Learning for Sim-to-Real System Identifications |

**L2 theme lens:** `representation` (df=115), `simulation-to-reality` (df=10), `simulation-generated` (df=2), `simulation-to-real` (df=6), `simulation-trained` (df=10), `simulationtrained` (df=4), `simulation-based` (df=13), `generalization` (df=82), `transformer` (df=64), `specific` (df=105), `generalize` (df=74), `parameterized` (df=43)

**L1 concentration lens:** *(none)*

Terms present in **both** lenses (strongest evidence): *(none)*

## 5. Local vocabulary analysis

The L2 lens marks the local research theme (direction of the l2-normalized TF-IDF field); the L1 lens marks terms whose probability mass is locally concentrated (feature allocation). Per Sec. 7.1 the two are graded differently: `df >= 4` may be read as an emergent shared topic, while `df <= 3` may only be a limited-source hypothesis that names its source documents.

### 5.1 Lens table for gap #1 (-0.30, -0.40)

| Lens | Term | Score | df | Status |
| --- | --- | --- | --- | --- |
| L2 theme | `representation` | 0.49345 | 115 | theme |
| L2 theme | `simulation-to-reality` | 0.46160 | 10 | theme |
| L2 theme | `simulation-generated` | 0.43401 | 2 | theme |
| L2 theme | `simulation-to-real` | 0.41870 | 6 | theme |
| L2 theme | `simulation-trained` | 0.41337 | 10 | theme |
| L2 theme | `generalization` | 0.40480 | 82 | theme |
| L2 theme | `generalize` | 0.40463 | 74 | theme |
| L2 theme | `simulation-privileged` | 0.40310 | 2 | theme |
| L2 theme | `reinforcement-learning` | 0.39970 | 5 | theme |
| L2 theme | `simulationtrained` | 0.39701 | 4 | theme |
| L2 theme | `manipulation-centric` | 0.39381 | 3 | theme |
| L2 theme | `loco-manipulation` | 0.37952 | 16 | theme |

### 5.2 Emergent shared topics (df >= 4)

_No L1 concentration term reaches this df at gap #1._

### 5.3 Limited-source hypotheses (df <= 3)

_None at gap #1._

### 5.4 Emergent shared topics across the archetype representatives

| Archetype | Location | Emergent shared topics (df >= 4) | Limited-source terms |
| --- | --- | --- | --- |
| Archetype A | (-0.30, -0.40) | *(none)* | 0 |
| Archetype B | (+0.00, +0.50) | *(none)* | 0 |
| Archetype C | (-0.20, +0.30) | *(none)* | 0 |

## 6. Distance-maximising baseline (Table 4 analogue)

The negative control of Obayashi et al. (2026) Sec. 8.8: pick the 16 grid points with the largest nearest-neighbour distance, once over the whole grid and once over the interior only (excluding `x = ±1` and `y = ±1`), then compare their mean scores with the practical front. An unconstrained novelty search maximises emptiness, not discovery value.

| Selection | d_nn | S | R | P_boundary | G |
| --- | --- | --- | --- | --- | --- |
| **Practical Pareto front (this report)** | 0.2198 | 0.8319 | 0.9842 | 0.6585 | 0.7019 |
| Distance-maximising, all grid | 0.3087 | 0.0719 | 0.0000 | 0.1582 | 0.0000 |
| Distance-maximising, interior only | 0.1893 | 0.2915 | 0.1863 | 0.3241 | 0.0424 |

All 15 unconstrained picks sit on the chart edge, and 0 of the 16 interior-only picks do. Restricting the search to the 361 interior points recovers support (`S` 0.072 -> 0.291) but still trails the practical front, which is the paper's point: distance alone is not a discovery criterion. Two caveats when reading this table. The distance column is the *fifth*-neighbour distance used throughout this report, not the nearest-neighbour distance of the paper's Table 4, so the absolute numbers are not comparable across the two studies. And `R` is reported as a diagnostic only: it rewards low surrogate uncertainty (Sec. 3.7), which is why it is excluded from the objectives. The front scoring high on `R` therefore says the selected locations sit in well-sampled regions of the surrogate, not that the front was optimised for it.

## 7. Evidence-constrained verbalization prompt

The block below is the **verbatim** Appendix A.1 prompt template from Obayashi et al. (2026), with only the placeholder file name `evidence_point_<x>_<y>.json` replaced. The attached evidence package for gap #1 — chart (-0.30, -0.40) — follows the template in the same block, so the whole block can be pasted into an LLM unchanged.

```text
You are participating in a controlled experiment.  A deterministic 
pipeline has analyzed a corpus of papers and exported a machine-computed 
**evidence package** for one location on its knowledge map — the attached 
`evidence_point_-0.30_-0.40.json`, as produced by `code/make_evidence.py`. 
No real paper occupies that location.  Your task is to write the 
**virtual document**: a description of the research that *would* occupy 
it. 

Evidence terms are **whole words**, deterministically reconstructed from 
the corpus text (each entry lists its attested `word_forms`).  No 
fragment decoding is needed. 

The package contains: 
- `theme_lens_L2` — words indicating the local research theme. 
- `concentration_lens_L1` — words whose probability mass is locally 
  concentrated; each carries `df`, the number of corpus documents 
  containing the word, and, where `df <= 3`, its `source_docs`. 
- `contributing_documents_top3` — the highest-weighted neighboring 
  papers (titles and weights). 
- `mixture_entropy_H`, `effective_contributing_documents`, 
  `relative_uncertainty_u` — how broad and how well-supported the 
  location is. 

Rules (binding) 
1. **Theme from the theme lens.**  Build the consensus research theme 
   from the L2 words and the contributing documents.  Words appearing 
   in BOTH lens lists carry the greatest weight.  Titles of 
   contributing documents may help you interpret the words, but the 
   description must not be a paraphrase of those titles. 
2. **Serendipity from the concentration lens, graded by df.**  Words 
   appearing only in the L1 list are candidates for speculative 
   additions.  If `df >= 4`: you may present the word as an emergent 
   shared topic.  If `df <= 3`: you may mention it ONLY as a 
   single-source hypothesis, explicitly citing its `source_docs` 
   (e.g. "as explored in only one neighboring study [doc 18]"). 
   Never present a `df <= 3` word as established regional knowledge. 
3. **No outside facts.**  Do not assert anything the evidence package 
   does not support.  Your general knowledge of robotics may be used 
   to connect the evidence into fluent prose, not to add claims absent 
   from it. 
4. **Use every listed word or account for it.**  All terms in the 
   package are corpus words that survived a noise filter; none is a 
   bibliographic fragment.  If you nevertheless judge a term 
   unusable, say so explicitly in one line rather than silently 
   dropping it. 
5. **Close with the evidence list.**  End your answer with a section 
   `Evidence used:` listing every word you relied on, each with its 
   df, plus any term you set aside under Rule 4. 

Deliverables 
- **Task A**: the virtual document, in English, 200–280 words, 
  structured as a research abstract (topic, approach, expected 
  contribution).  Include a one-line caveat reflecting 
  `relative_uncertainty_u` and `effective_contributing_documents`. 
- **Task B**: a 45-word summary of the same virtual document. 
Output Task A, then Task B, then the `Evidence used:` list.  Do not 
include anything else — no reasoning trace, no extra sections. 

--- attached: evidence_point_-0.30_-0.40.json ---
{
  "location": {
    "x": -0.3,
    "y": -0.4
  },
  "theme_lens_L2": [
    {
      "term": "representation",
      "weight": 0.49345,
      "df": 115,
      "word_forms": [
        "represent",
        "representation",
        "representational",
        "representations",
        "represented",
        "representing",
        "represents"
      ]
    },
    {
      "term": "simulation-to-reality",
      "weight": 0.4616,
      "df": 10,
      "word_forms": [
        "simulation-to-reality"
      ]
    },
    {
      "term": "simulation-generated",
      "weight": 0.43401,
      "df": 2,
      "word_forms": [
        "simulation-generated"
      ]
    },
    {
      "term": "simulation-to-real",
      "weight": 0.4187,
      "df": 6,
      "word_forms": [
        "simulation-to-real"
      ]
    },
    {
      "term": "simulation-trained",
      "weight": 0.41337,
      "df": 10,
      "word_forms": [
        "simulation-trained"
      ]
    },
    {
      "term": "generalization",
      "weight": 0.4048,
      "df": 82,
      "word_forms": [
        "generalisation",
        "generalising",
        "generality",
        "generalization",
        "generalizing"
      ]
    },
    {
      "term": "generalize",
      "weight": 0.40463,
      "df": 74,
      "word_forms": [
        "generalizations",
        "generalize",
        "generalized",
        "generalizes"
      ]
    },
    {
      "term": "simulation-privileged",
      "weight": 0.4031,
      "df": 2,
      "word_forms": [
        "simulation-privileged"
      ]
    },
    {
      "term": "reinforcement-learning",
      "weight": 0.3997,
      "df": 5,
      "word_forms": [
        "reinforcement-learning"
      ]
    },
    {
      "term": "simulationtrained",
      "weight": 0.39701,
      "df": 4,
      "word_forms": [
        "simulationtrained"
      ]
    },
    {
      "term": "manipulation-centric",
      "weight": 0.39381,
      "df": 3,
      "word_forms": [
        "manipulation-centric"
      ]
    },
    {
      "term": "loco-manipulation",
      "weight": 0.37952,
      "df": 16,
      "word_forms": [
        "loco-manipulation"
      ]
    }
  ],
  "concentration_lens_L1": [],
  "contributing_documents_top3": [
    {
      "doc": "doc 30",
      "source": "https://arxiv.org/abs/2604.08508v3",
      "is_seed": false,
      "title": "Sumo: Dynamic and Generalizable Whole-Body Loco-Manipulation",
      "authors": [
        "John Z. Zhang",
        "Maks Sorokin",
        "Jan Brüdigam"
      ],
      "year": 2026,
      "regime": "whole-body control · legged",
      "weight": 0.0262
    },
    {
      "doc": "doc 18",
      "source": "https://arxiv.org/abs/2609.29017v1",
      "is_seed": false,
      "title": "CALM: Current Aligned Link Manipulation for Single Arm Oversized Object Lifting",
      "authors": [
        "Jun Hu",
        "Sihan Chen",
        "Kosta Jovanovic"
      ],
      "year": 2026,
      "regime": "whole-body control · legged",
      "weight": 0.0261
    },
    {
      "doc": "doc 53",
      "source": "https://arxiv.org/abs/2607.11874v1",
      "is_seed": false,
      "title": "A Minimalist Retargeting-Guided Reinforcement Learning Recipe for Dexterous Manipulation",
      "authors": [
        "Yunhai Feng",
        "Natalie Leung",
        "Jiaxuan Wang"
      ],
      "year": 2026,
      "regime": "whole-body control · legged",
      "weight": 0.0254
    }
  ],
  "mixture_entropy_H": 0.6144,
  "effective_contributing_documents": 64.01,
  "relative_uncertainty_u": 0.50007
}
```

Output expectations from the template: Task A is a 200–280-word virtual abstract, Task B an exactly 45-word summary, followed by an `Evidence used:` list. The audit checklist in Appendix A.2 applies unchanged.

## 8. Reproduce and verify

```bash
.venv/bin/python -m src.harvest --verify-only
.venv/bin/python -m src.embed   --verify-only
.venv/bin/python -m src.manifold --verify-only
.venv/bin/python -m src.pareto  --verify-only
.venv/bin/python -m src.report   --verify-only
```

## 9. Caveats

- Novelty is **corpus-relative**. These are gaps in a 120-paper arXiv sample, not proof that the topics are unexplored in the wider literature.
- The vocabulary and the term statistics come from **full text** extracted from each paper's PDF, not from abstracts. Section boundaries are recovered by heading detection, so a paper whose headings the PDF text layer mangles contributes a slightly different term distribution than its author intended.
- The corpus is founded on 0 user-curated seeding papers plus a per-regime harvest quota. A regime whose query returns few candidates fills its quota from the top results by relevance and has no headroom beyond review rejection.
- The reliability diagnostic `R` is reported but, per Sec. 4.3, is deliberately **not** a Pareto objective: maximizing low uncertainty favours already-dense regions.

