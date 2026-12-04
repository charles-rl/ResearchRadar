# ResearchRadar — Supported Knowledge Gaps in Robot Learning

Automated Knowledge Manifold Optimization (KMO) over a 100-document corpus spanning conflicting robotics regimes: human demonstrations · physical interactions, zero-shot sim-to-real transfer · deep reinforcement, whole-body control · real world, offline · models, dexterous manipulation · unseen objects. The corpus is founded on user-curated seeding papers and expanded by a recency-bounded arXiv harvest.

Method: Obayashi et al. (2026), *Knowledge Manifold Optimization*. Corpus `100` documents (0 seeding + 100 harvested; whole-body control · real world 20, zero-shot sim-to-real transfer · deep reinforcement 21, dexterous manipulation · unseen objects 17, human demonstrations · physical interactions 23, offline · models 19), represented as within-word character 4-7-gram TF-IDF (paper Sec. 5.2); no language model participates in any objective (100 documents on the chart).

All novelty statements are **relative to this corpus** and are not claims of global scientific novelty.

## 1. Knowledge Manifold

| Quantity | Value |
| --- | --- |
| Chart | Ω = [−1, 1]², fixed |
| Documents | 100 |
| Corpus composition | 0 seeding papers (`doc 1`-`doc 0`) + 100 harvested (whole-body control · real world 20, zero-shot sim-to-real transfer · deep reinforcement 21, dexterous manipulation · unseen objects 17, human demonstrations · physical interactions 23, offline · models 19) |
| Harvest window | arXiv `submittedDate` from 2021 (= earliest seed year minus the offset, floored by the lookback limit) |
| Gauge-fixing anchors | 9 (8 perimeter + 1 central) |
| Stress minimization | metric stress 0.15, Spearman(distance) 0.5665 |
| Evaluation grid | 21 × 21 = 441 candidates |
| SPH bandwidth h (global) | 0.94 |
| Adaptive neighbourhood | 8 nearest documents |
| White-space quantiles (this corpus) | q20 0.0543, q60 0.0935, q85 0.1359, q98 0.3253 |
| White-space quantiles (paper) | q20 0.0517, q60 0.1000, q85 0.1376, q98 0.2000 |

The band-pass window for `W` is recomputed on this corpus's own nearest-document distances (`use_empirical_quantiles: true`), because the paper's quantiles belong to its aerodynamic corpus at a different map scale. The paper's values are retained here as the documented reference.

## 2. Practical Pareto front

Exact pairwise dominance over all 441 candidates gives **34 non-dominated** points; requiring `W(x) > 0.0` (Eq. 25) leaves the **32 practical gaps** below, ranked by Euclidean distance to the ideal corner (1, 1, 1, 1). Points on the chart's outer edge stay in the front but are interpreted cautiously (Sec. 4.5).

| Rank | x | y | P_boundary | W | G | S | d_ideal | Archetype | N_eff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | -0.30 | -0.30 | 0.701 | 1.000 | 0.930 | 0.833 | 0.3495 | Archetype A | 51.8 |
| 2 | +0.30 | +0.10 | 0.618 | 1.000 | 0.981 | 0.896 | 0.3968 | Archetype B | 53.2 |
| 3 | +0.00 | +0.30 | 0.606 | 1.000 | 1.000 | 0.824 | 0.4320 | Archetype C | 54.3 |
| 4 | +0.40 | +0.00 | 0.627 | 1.000 | 0.935 | 0.748 | 0.4548 | Archetype B | 50.5 |
| 5 | +0.40 | -0.20 | 0.732 | 0.895 | 0.845 | 0.679 | 0.4581 | Archetype D | 49.0 |
| 6 | -0.20 | -0.30 | 0.724 | 0.882 | 1.000 | 0.654 | 0.4585 | Archetype A | 50.0 |
| 7 | +0.10 | +0.30 | 0.553 | 1.000 | 0.919 | 0.934 | 0.4591 | Archetype C | 55.9 |
| 8 | +0.30 | +0.20 | 0.522 | 1.000 | 0.840 | 0.952 | 0.5066 | Archetype E | 55.5 |
| 9 | +0.30 | +0.00 | 0.692 | 1.000 | 1.000 | 0.592 | 0.5115 | Archetype B | 49.9 |
| 10 | +0.40 | +0.10 | 0.533 | 0.829 | 0.816 | 0.938 | 0.5341 | Archetype B | 53.1 |
| 11 | +0.50 | -0.20 | 0.713 | 1.000 | 0.667 | 0.676 | 0.5467 | Archetype D | 48.8 |
| 12 | +0.50 | -0.30 | 0.729 | 1.000 | 0.589 | 0.734 | 0.5597 | Archetype D | 48.9 |
| 13 | +0.30 | -0.20 | 0.734 | 1.000 | 1.000 | 0.494 | 0.5722 | Archetype D | 47.8 |
| 14 | -0.20 | -0.20 | 0.744 | 1.000 | 1.000 | 0.452 | 0.6048 | Archetype A | 47.4 |
| 15 | -0.30 | -0.50 | 0.669 | 0.617 | 0.596 | 0.882 | 0.6581 | Archetype A | 52.1 |
| 16 | -0.40 | -0.40 | 0.602 | 0.614 | 0.624 | 0.954 | 0.6716 | Archetype A | 52.5 |
| 17 | +0.20 | +0.30 | 0.498 | 0.561 | 0.812 | 0.961 | 0.6935 | Archetype E | 56.7 |
| 18 | +0.20 | +0.40 | 0.428 | 0.772 | 0.653 | 0.962 | 0.7079 | Archetype C | 56.9 |
| 19 | +0.10 | +0.50 | 0.435 | 1.000 | 0.574 | 0.978 | 0.7081 | Archetype C | 55.9 |
| 20 | -0.10 | -0.10 | 0.784 | 0.971 | 1.000 | 0.300 | 0.7332 | Archetype F | 39.2 |
| 21 | +0.40 | +0.20 | 0.415 | 0.674 | 0.698 | 0.975 | 0.7352 | Archetype E | 54.9 |
| 22 | +0.00 | -0.10 | 0.781 | 1.000 | 1.000 | 0.278 | 0.7548 | Archetype F | 35.4 |
| 23 | -0.40 | -0.30 | 0.606 | 0.390 | 0.728 | 0.896 | 0.7824 | Archetype A | 53.4 |
| 24 | -0.60 | -0.40 | 0.511 | 1.000 | 0.360 | 0.961 | 0.8063 | Archetype G | 52.1 |
| 25 | -0.60 | -0.30 | 0.434 | 1.000 | 0.419 | 0.987 | 0.8111 | Archetype G | 53.0 |
| 26 | +0.20 | +0.20 | 0.522 | 0.285 | 0.982 | 0.827 | 0.8779 | Archetype E | 55.1 |
| 27 | +0.00 | +0.20 | 0.614 | 0.239 | 1.000 | 0.748 | 0.8899 | Archetype C | 51.2 |
| 28 | -0.60 | -0.20 | 0.250 | 0.787 | 0.477 | 0.982 | 0.9390 | Archetype G | 53.4 |
| 29 | -0.30 | -0.40 | 0.685 | 0.040 | 0.750 | 0.908 | 1.0451 | Archetype A | 52.4 |
| 30 | +0.30 | +0.30 | 0.406 | 0.072 | 0.697 | 1.000 | 1.1424 | Archetype E | 56.6 |
| 31 | -0.50 | -0.10 | 0.062 | 0.153 | 0.708 | 0.967 | 1.2976 | Archetype G | 53.7 |
| 32 | +0.30 | +0.70 | 0.194 | 0.108 | 0.256 | 1.000 | 1.4133 | Archetype H | 53.4 |

## 3. Discovery archetypes

Per Sec. 4.7 the front is a structured set, not a ranked list: nearby points represent the same opportunity. Single-linkage grouping at radius `0.35` yields 8 archetypes.

| Archetype | Points | Representative | Objectives | d_ideal |
| --- | --- | --- | --- | --- |
| Archetype A | 7 | (-0.30, -0.30) | P_boundary 0.70, W 1.00, G 0.93, S 0.83 | 0.3495 |
| Archetype B | 4 | (+0.30, +0.10) | P_boundary 0.62, W 1.00, G 0.98, S 0.90 | 0.3968 |
| Archetype C | 5 | (+0.00, +0.30) | P_boundary 0.61, W 1.00, G 1.00, S 0.82 | 0.4320 |
| Archetype D | 4 | (+0.40, -0.20) | P_boundary 0.73, W 0.89, G 0.85, S 0.68 | 0.4581 |
| Archetype E | 5 | (+0.30, +0.20) | P_boundary 0.52, W 1.00, G 0.84, S 0.95 | 0.5066 |
| Archetype F | 2 | (-0.10, -0.10) | P_boundary 0.78, W 0.97, G 1.00, S 0.30 | 0.7332 |
| Archetype G | 4 | (-0.60, -0.40) | P_boundary 0.51, W 1.00, G 0.36, S 0.96 | 0.8063 |
| Archetype H | 1 | (+0.30, +0.70) | P_boundary 0.19, W 0.11, G 0.26, S 1.00 | 1.4133 |

## 4. Deep dive: top 3 Pareto archetypes

### Archetype A — gap #1 at (-0.30, -0.30)

**7** points in this archetype. Objectives: **P_boundary 0.701**, **W 1.000**, **G 0.930**, **S 0.833**; distance to ideal `0.3495`.

Eq. 6 regime mixture over the **named corpus regions** (the map colours), global and adaptive weights:

| Corpus region | global | adaptive |
| --- | --- | --- |
| human demonstrations · physical interactions | 0.124 | 0.000 |
| zero-shot sim-to-real transfer · deep reinforcement | 0.271 | 0.112 |
| whole-body control · real world | 0.419 | 0.888 |
| offline · models | 0.050 | 0.000 |
| dexterous manipulation · unseen objects | 0.136 | 0.000 |

Eq. 6 cluster mixture at the two resolutions the boundary objective is computed from (Sec. 3.2). Cluster `c` at K=5 is unrelated to cluster `c` at K=8, so the two blocks are never read across:

##### K=5 Discovery level

| Cluster | Documents | global |
| --- | --- | --- |
| K5·1 Region 5 | 1 | 0.002 |
| K5·2 zero-shot generalization · reward | 52 | 0.284 |
| K5·3 success rate · deep reinforcement | 14 | 0.235 |
| K5·4 sim-to-real gap · whole-body control | 27 | 0.461 |
| K5·5 human hand-object · hand | 6 | 0.018 |

##### K=8 Reference level

| Cluster | Documents | global | adaptive |
| --- | --- | --- | --- |
| K8·1 robotic manipulation · representations | 6 | 0.001 | 0.000 |
| K8·2 input · pose | 4 | 0.032 | 0.000 |
| K8·3 zero-shot sim-to-real transfer · success rate | 24 | 0.343 | 0.292 |
| K8·4 Region 8 | 1 | 0.001 | 0.000 |
| K8·5 human demonstrations · dynamically feasible | 24 | 0.106 | 0.000 |
| K8·6 hand · design | 5 | 0.083 | 0.401 |
| K8·7 whole-body control · action space | 25 | 0.404 | 0.306 |
| K8·8 language models · decision | 11 | 0.030 | 0.000 |


Mixture entropy `H = 0.709`; effective contributing documents `N_eff = 51.8`; top-3 weight concentration `T3 = 0.099`; 5th-neighbour distance `d5 = 0.221`; relative uncertainty `u = 0.5180` (RBF surrogate; Matern `0.5020`).

##### Top 5 contributing anchor papers

| Document | Weight | Regime | Year | Origin | Title |
| --- | --- | --- | --- | --- | --- |
| `doc 36` | 0.0338 | whole-body control · real world | 2024 | harvested | Learning Time-Optimal and Speed-Adjustable Tactile In-Hand Manipulation |
| `doc 32` | 0.0327 | whole-body control · real world | 2026 | harvested | Closing the Reality Gap: Zero-Shot Sim-to-Real Deployment for Dexterous Force-Based Grasping and Manipulation |
| `doc 71` | 0.0326 | whole-body control · real world | 2026 | harvested | Tacmap: Bridging the Tactile Sim-to-Real Gap via Geometry-Consistent Penetration Depth Map |
| `doc 30` | 0.0319 | zero-shot sim-to-real transfer · deep reinforcement | 2025 | harvested | Zero-shot Sim-to-Real Transfer for Reinforcement Learning-based Visual Servoing of Soft Continuum Arms |
| `doc 65` | 0.0308 | whole-body control · real world | 2026 | harvested | Learning Reactive Dexterous Grasping via Hierarchical Task-Space RL Planning and Joint-Space QP Control |

**L2 theme lens:** `representation` (df=91), `simulation-to-reality` (df=5), `reinforcement-learning` (df=3), `demonstration-based` (df=2), `manipulation-centric` (df=2), `observation` (df=98), `simulation-specific` (df=2), `orientation` (df=62), `simulation-trained` (df=5), `simulation-to-real` (df=4), `loco-manipulation` (df=10), `reconfiguration` (df=3)

**L1 concentration lens:** *(none)*

Terms present in **both** lenses (strongest evidence): *(none)*

### Archetype B — gap #2 at (+0.30, +0.10)

**4** points in this archetype. Objectives: **P_boundary 0.618**, **W 1.000**, **G 0.981**, **S 0.896**; distance to ideal `0.3968`.

Eq. 6 regime mixture over the **named corpus regions** (the map colours), global and adaptive weights:

| Corpus region | global | adaptive |
| --- | --- | --- |
| human demonstrations · physical interactions | 0.340 | 0.494 |
| zero-shot sim-to-real transfer · deep reinforcement | 0.191 | 0.000 |
| whole-body control · real world | 0.056 | 0.000 |
| offline · models | 0.364 | 0.506 |
| dexterous manipulation · unseen objects | 0.049 | 0.000 |

Eq. 6 cluster mixture at the two resolutions the boundary objective is computed from (Sec. 3.2). Cluster `c` at K=5 is unrelated to cluster `c` at K=8, so the two blocks are never read across:

##### K=5 Discovery level

| Cluster | Documents | global |
| --- | --- | --- |
| K5·1 Region 5 | 1 | 0.006 |
| K5·2 zero-shot generalization · reward | 52 | 0.694 |
| K5·3 success rate · deep reinforcement | 14 | 0.201 |
| K5·4 sim-to-real gap · whole-body control | 27 | 0.074 |
| K5·5 human hand-object · hand | 6 | 0.025 |

##### K=8 Reference level

| Cluster | Documents | global | adaptive |
| --- | --- | --- | --- |
| K8·1 robotic manipulation · representations | 6 | 0.076 | 0.000 |
| K8·2 input · pose | 4 | 0.060 | 0.001 |
| K8·3 zero-shot sim-to-real transfer · success rate | 24 | 0.234 | 0.112 |
| K8·4 Region 8 | 1 | 0.005 | 0.000 |
| K8·5 human demonstrations · dynamically feasible | 24 | 0.261 | 0.451 |
| K8·6 hand · design | 5 | 0.013 | 0.000 |
| K8·7 whole-body control · action space | 25 | 0.169 | 0.272 |
| K8·8 language models · decision | 11 | 0.182 | 0.165 |


Mixture entropy `H = 0.555`; effective contributing documents `N_eff = 53.2`; top-3 weight concentration `T3 = 0.096`; 5th-neighbour distance `d5 = 0.235`; relative uncertainty `u = 0.5181` (RBF surrogate; Matern `0.5021`).

##### Top 5 contributing anchor papers

| Document | Weight | Regime | Year | Origin | Title |
| --- | --- | --- | --- | --- | --- |
| `doc 84` | 0.0328 | human demonstrations · physical interactions | 2024 | harvested | DemoStart: Demonstration-led auto-curriculum applied to sim-to-real with multi-fingered robots |
| `doc 77` | 0.0320 | offline · models | 2024 | harvested | Grasp Anything: Combining Teacher-Augmented Policy Gradient Learning with Instance Segmentation to Grasp Arbitrary Objects |
| `doc 16` | 0.0313 | offline · models | 2023 | harvested | HACMan: Learning Hybrid Actor-Critic Maps for 6D Non-Prehensile Manipulation |
| `doc 72` | 0.0305 | offline · models | 2025 | harvested | Iterative Compositional Data Generation for Robot Control |
| `doc 96` | 0.0298 | offline · models | 2023 | harvested | Learning Hierarchical Interactive Multi-Object Search for Mobile Manipulation |

**L2 theme lens:** `representation` (df=91), `reinforcement-learning` (df=3), `demonstration-based` (df=2), `manipulation-centric` (df=2), `observation` (df=98), `simulation-specific` (df=2), `generalization` (df=66), `simulation-to-reality` (df=5), `simulation-trained` (df=5), `transformer` (df=51), `environment-specific` (df=4), `orientation` (df=62)

**L1 concentration lens:** *(none)*

Terms present in **both** lenses (strongest evidence): *(none)*

### Archetype C — gap #3 at (+0.00, +0.30)

**5** points in this archetype. Objectives: **P_boundary 0.606**, **W 1.000**, **G 1.000**, **S 0.824**; distance to ideal `0.4320`.

Eq. 6 regime mixture over the **named corpus regions** (the map colours), global and adaptive weights:

| Corpus region | global | adaptive |
| --- | --- | --- |
| human demonstrations · physical interactions | 0.487 | 1.000 |
| zero-shot sim-to-real transfer · deep reinforcement | 0.088 | 0.000 |
| whole-body control · real world | 0.085 | 0.000 |
| offline · models | 0.172 | 0.000 |
| dexterous manipulation · unseen objects | 0.169 | 0.000 |

Eq. 6 cluster mixture at the two resolutions the boundary objective is computed from (Sec. 3.2). Cluster `c` at K=5 is unrelated to cluster `c` at K=8, so the two blocks are never read across:

##### K=5 Discovery level

| Cluster | Documents | global |
| --- | --- | --- |
| K5·1 Region 5 | 1 | 0.001 |
| K5·2 zero-shot generalization · reward | 52 | 0.673 |
| K5·3 success rate · deep reinforcement | 14 | 0.105 |
| K5·4 sim-to-real gap · whole-body control | 27 | 0.146 |
| K5·5 human hand-object · hand | 6 | 0.075 |

##### K=8 Reference level

| Cluster | Documents | global | adaptive |
| --- | --- | --- | --- |
| K8·1 robotic manipulation · representations | 6 | 0.036 | 0.000 |
| K8·2 input · pose | 4 | 0.049 | 0.000 |
| K8·3 zero-shot sim-to-real transfer · success rate | 24 | 0.117 | 0.000 |
| K8·4 Region 8 | 1 | 0.001 | 0.000 |
| K8·5 human demonstrations · dynamically feasible | 24 | 0.394 | 0.479 |
| K8·6 hand · design | 5 | 0.014 | 0.000 |
| K8·7 whole-body control · action space | 25 | 0.262 | 0.502 |
| K8·8 language models · decision | 11 | 0.127 | 0.019 |


Mixture entropy `H = 0.612`; effective contributing documents `N_eff = 54.3`; top-3 weight concentration `T3 = 0.098`; 5th-neighbour distance `d5 = 0.266`; relative uncertainty `u = 0.5181` (RBF surrogate; Matern `0.5021`).

##### Top 5 contributing anchor papers

| Document | Weight | Regime | Year | Origin | Title |
| --- | --- | --- | --- | --- | --- |
| `doc 9` | 0.0330 | human demonstrations · physical interactions | 2026 | harvested | Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning |
| `doc 97` | 0.0324 | human demonstrations · physical interactions | 2024 | harvested | Cross-Embodiment Dexterous Grasping with Reinforcement Learning |
| `doc 17` | 0.0324 | human demonstrations · physical interactions | 2025 | harvested | RetrDex: Efficient Object Retrieval in Cluttered Scenes with a Dexterous Hand |
| `doc 84` | 0.0293 | human demonstrations · physical interactions | 2024 | harvested | DemoStart: Demonstration-led auto-curriculum applied to sim-to-real with multi-fingered robots |
| `doc 51` | 0.0286 | human demonstrations · physical interactions | 2026 | harvested | DreamPlan: Efficient Reinforcement Fine-Tuning of Vision-Language Planners via Video World Models |

**L2 theme lens:** `representation` (df=91), `demonstration-based` (df=2), `reinforcement-learning` (df=3), `manipulation-centric` (df=2), `simulation-to-reality` (df=5), `observation` (df=98), `simulation-specific` (df=2), `simulation-trained` (df=5), `generalization` (df=66), `reconfiguration` (df=3), `manipulation` (df=98), `orientation` (df=62)

**L1 concentration lens:** *(none)*

Terms present in **both** lenses (strongest evidence): *(none)*

## 5. Local vocabulary analysis

The L2 lens marks the local research theme (direction of the l2-normalized TF-IDF field); the L1 lens marks terms whose probability mass is locally concentrated (feature allocation). Per Sec. 7.1 the two are graded differently: `df >= 4` may be read as an emergent shared topic, while `df <= 3` may only be a limited-source hypothesis that names its source documents.

### 5.1 Lens table for gap #1 (-0.30, -0.30)

| Lens | Term | Score | df | Status |
| --- | --- | --- | --- | --- |
| L2 theme | `representation` | 0.53683 | 91 | theme |
| L2 theme | `simulation-to-reality` | 0.42975 | 5 | theme |
| L2 theme | `reinforcement-learning` | 0.42508 | 3 | theme |
| L2 theme | `demonstration-based` | 0.41077 | 2 | theme |
| L2 theme | `manipulation-centric` | 0.40523 | 2 | theme |
| L2 theme | `observation` | 0.39767 | 98 | theme |
| L2 theme | `simulation-specific` | 0.39319 | 2 | theme |
| L2 theme | `orientation` | 0.39262 | 62 | theme |
| L2 theme | `simulation-trained` | 0.38950 | 5 | theme |
| L2 theme | `simulation-to-real` | 0.38934 | 4 | theme |
| L2 theme | `loco-manipulation` | 0.38323 | 10 | theme |
| L2 theme | `reconfiguration` | 0.38277 | 3 | theme |

### 5.2 Emergent shared topics (df >= 4)

_No L1 concentration term reaches this df at gap #1._

### 5.3 Limited-source hypotheses (df <= 3)

_None at gap #1._

### 5.4 Emergent shared topics across the archetype representatives

| Archetype | Location | Emergent shared topics (df >= 4) | Limited-source terms |
| --- | --- | --- | --- |
| Archetype A | (-0.30, -0.30) | *(none)* | 0 |
| Archetype B | (+0.30, +0.10) | *(none)* | 0 |
| Archetype C | (+0.00, +0.30) | *(none)* | 0 |

## 6. Distance-maximising baseline (Table 4 analogue)

The negative control of Obayashi et al. (2026) Sec. 8.8: pick the 16 grid points with the largest nearest-neighbour distance, once over the whole grid and once over the interior only (excluding `x = ±1` and `y = ±1`), then compare their mean scores with the practical front. An unconstrained novelty search maximises emptiness, not discovery value.

| Selection | d_nn | S | R | P_boundary | G |
| --- | --- | --- | --- | --- | --- |
| **Practical Pareto front (this report)** | 0.2294 | 0.8116 | 0.9920 | 0.5663 | 0.7768 |
| Distance-maximising, all grid | 0.3503 | 0.0876 | 0.0000 | 0.0983 | 0.0000 |
| Distance-maximising, interior only | 0.2294 | 0.1681 | 0.0413 | 0.2546 | 0.0120 |

All 13 unconstrained picks sit on the chart edge, and 0 of the 16 interior-only picks do. Restricting the search to the 361 interior points recovers support (`S` 0.088 -> 0.168) but still trails the practical front, which is the paper's point: distance alone is not a discovery criterion. Two caveats when reading this table. The distance column is the *fifth*-neighbour distance used throughout this report, not the nearest-neighbour distance of the paper's Table 4, so the absolute numbers are not comparable across the two studies. And `R` is reported as a diagnostic only: it rewards low surrogate uncertainty (Sec. 3.7), which is why it is excluded from the objectives. The front scoring high on `R` therefore says the selected locations sit in well-sampled regions of the surrogate, not that the front was optimised for it.

## 7. Evidence-constrained verbalization prompt

The block below is the **verbatim** Appendix A.1 prompt template from Obayashi et al. (2026), with only the placeholder file name `evidence_point_<x>_<y>.json` replaced. The attached evidence package for gap #1 — chart (-0.30, -0.30) — follows the template in the same block, so the whole block can be pasted into an LLM unchanged.

```text
You are participating in a controlled experiment.  A deterministic 
pipeline has analyzed a corpus of papers and exported a machine-computed 
**evidence package** for one location on its knowledge map — the attached 
`evidence_point_-0.30_-0.30.json`, as produced by `code/make_evidence.py`. 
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

--- attached: evidence_point_-0.30_-0.30.json ---
{
  "location": {
    "x": -0.3,
    "y": -0.3
  },
  "theme_lens_L2": [
    {
      "term": "representation",
      "weight": 0.53683,
      "df": 91,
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
      "weight": 0.42975,
      "df": 5,
      "word_forms": [
        "simulation-to-reality"
      ]
    },
    {
      "term": "reinforcement-learning",
      "weight": 0.42508,
      "df": 3,
      "word_forms": [
        "reinforcement-learning"
      ]
    },
    {
      "term": "demonstration-based",
      "weight": 0.41077,
      "df": 2,
      "word_forms": [
        "demonstration-based"
      ]
    },
    {
      "term": "manipulation-centric",
      "weight": 0.40523,
      "df": 2,
      "word_forms": [
        "manipulation-centric"
      ]
    },
    {
      "term": "observation",
      "weight": 0.39767,
      "df": 98,
      "word_forms": [
        "observation",
        "observational",
        "observations",
        "observe",
        "observed",
        "observer",
        "observes",
        "observing"
      ]
    },
    {
      "term": "simulation-specific",
      "weight": 0.39319,
      "df": 2,
      "word_forms": [
        "simulation-specific"
      ]
    },
    {
      "term": "orientation",
      "weight": 0.39262,
      "df": 62,
      "word_forms": [
        "orient",
        "orientation",
        "orientational",
        "orientations",
        "oriented",
        "orienting"
      ]
    },
    {
      "term": "simulation-trained",
      "weight": 0.3895,
      "df": 5,
      "word_forms": [
        "simulation-trained"
      ]
    },
    {
      "term": "simulation-to-real",
      "weight": 0.38934,
      "df": 4,
      "word_forms": [
        "simulation-to-real"
      ]
    },
    {
      "term": "loco-manipulation",
      "weight": 0.38323,
      "df": 10,
      "word_forms": [
        "loco-manipulation"
      ]
    },
    {
      "term": "reconfiguration",
      "weight": 0.38277,
      "df": 3,
      "word_forms": [
        "reconfiguration",
        "reconfigurations",
        "reconfigure",
        "reconfigured",
        "reconfigures",
        "reconfiguring"
      ]
    }
  ],
  "concentration_lens_L1": [],
  "contributing_documents_top3": [
    {
      "doc": "doc 36",
      "source": "https://arxiv.org/abs/2411.13148v1",
      "is_seed": false,
      "title": "Learning Time-Optimal and Speed-Adjustable Tactile In-Hand Manipulation",
      "authors": [
        "Johannes Pitz",
        "Lennart Röstel",
        "Leon Sievers"
      ],
      "year": 2024,
      "regime": "whole-body control · real world",
      "weight": 0.0338
    },
    {
      "doc": "doc 32",
      "source": "https://arxiv.org/abs/2601.02778v2",
      "is_seed": false,
      "title": "Closing the Reality Gap: Zero-Shot Sim-to-Real Deployment for Dexterous Force-Based Grasping and Manipulation",
      "authors": [
        "Zhe Zhao",
        "Haoyu Dong",
        "Zhengmao He"
      ],
      "year": 2026,
      "regime": "whole-body control · real world",
      "weight": 0.0327
    },
    {
      "doc": "doc 71",
      "source": "https://arxiv.org/abs/2602.21625v2",
      "is_seed": false,
      "title": "Tacmap: Bridging the Tactile Sim-to-Real Gap via Geometry-Consistent Penetration Depth Map",
      "authors": [
        "Lei Su",
        "Zhijie Peng",
        "Renyuan Ren"
      ],
      "year": 2026,
      "regime": "whole-body control · real world",
      "weight": 0.0326
    }
  ],
  "mixture_entropy_H": 0.7086,
  "effective_contributing_documents": 51.83,
  "relative_uncertainty_u": 0.517986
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

- Novelty is **corpus-relative**. These are gaps in a 100-paper arXiv sample, not proof that the topics are unexplored in the wider literature.
- The vocabulary and the term statistics come from **full text** extracted from each paper's PDF, not from abstracts. Section boundaries are recovered by heading detection, so a paper whose headings the PDF text layer mangles contributes a slightly different term distribution than its author intended.
- The corpus is founded on 0 user-curated seeding papers plus a per-regime harvest quota. A regime whose query returns few candidates fills its quota from the top results by relevance and has no headroom beyond review rejection.
- The reliability diagnostic `R` is reported but, per Sec. 4.3, is deliberately **not** a Pareto objective: maximizing low uncertainty favours already-dense regions.

