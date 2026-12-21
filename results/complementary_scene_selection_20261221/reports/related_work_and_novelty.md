# Related Work & Honest Novelty Audit: SPADE-Calib Complementary Scene Selection

**Date:** 2026-12-21  
**Role:** Agent E-Part1 — Related Work & Novelty Auditor  
**Companion Table:** [`tables/related_work.csv`](../tables/related_work.csv) (30 verified papers)

> **Verification Policy:** Every paper, author list, venue, year, and DOI/arXiv identifier listed in this report and in `related_work.csv` was verified via web search. No DOIs, venues, years, or arXiv IDs were inferred or fabricated. Note that a search for `"Wen" 2026 LiDAR-camera calibration observability/scene selection` did **not** locate a verified LiDAR-camera complementary scene selection paper by Wen et al. (2026) — Dr. Weisong Wen's recent 2026 work found in search addresses degeneracy-robust multi-sensor fusion (*FAST-LIVGO*) rather than LiDAR-camera complementary scene selection — so no unverified Wen (2026) entry was inserted.

---

## 1. Landscape Synthesis by Topic

### 1.1 Targetless LiDAR–Camera Extrinsic Calibration (Motion, Structure & Direct)
- **Motion-based / Hand-Eye with unknown monocular scale:** Taylor & Nieto (2016, T-RO) and Ishikawa et al. (2018, IROS) established motion-based targetless initialization and refinement; Wodtko et al. (2021, 3DV; arXiv 2022) formulated globally optimal *multi-scale* monocular Hand-Eye calibration via dual-quaternion QCQP.
- **Joint optimization / Bundle Adjustment:** Zhen et al. (2019, RA-L) coupled stereo BA and LiDAR point-to-plane ICP over common poses. Tu et al. (2022, IROS) extended this to joint multi-camera–LiDAR SfM with point/line/plane residuals. PBACalib (Chen et al., 2023, RA-L) and Li et al. (2023, arXiv:2308.12629) introduced plane-constrained BA with explicit uncertainty weighting (and a confidence factor in PBACalib).
- **Direct & Degeneracy-Aware Cross-Modality:** Pandey et al. (2015, JFR; AAAI 2012) aligned intensity via mutual information; Koide et al. (2023, ICRA) introduced single-shot/multi-view NID matching. **CMSC** (Ou et al., 2024, T-IV) directly addresses translation degeneracy under low-rotation ground-vehicle motion via cross-modality structure consistency.

### 1.2 Multi-Modal Edge & Distance-Transform Refinement
- Levinson & Thrun (2013, RSS), Castorena et al. (2016, ICASSP), and Yuan et al. (2021, RA-L) established edge-based targetless alignment between 3D depth discontinuities and 2D image gradients.
- **EdgeCalib** (Li et al., 2024, RA-L; arXiv 2023) accumulates multi-frame weighted edges over a Euclidean distance transform (DT). **MFCalib** (Ye et al., 2024, IROS) handles single-shot multi-feature edges (depth-continuous, depth-discontinuous, intensity-discontinuous). **Galibr** (Song et al., 2024, IV) performs sequential ground-plane initialization followed by edge-based refinement. Jeong et al. (2026, *Sensors*) aligns class-agnostic boundary masks with DT + IoU + SPSA optimization.

### 1.3 Degeneracy-Aware LiDAR Registration
- Zhang et al. (2016, ICRA) formalized Hessian eigensystem degeneracy detection and solution remapping for optimization-based state estimation.
- **X-ICP** (Tuna et al., 2024, T-RO; arXiv 2022) introduced fine-grained correspondence-level translational/rotational localizability analysis and constrained optimization that freezes/dampens degenerate directions within LiDAR ICP. Crucially, both operate *within* the registration modality rather than recruiting a complementary sensor/feature modality from unused scenes.

### 1.4 Observability-Aware Calibration & Information-Theoretic Selection (D-opt / E-opt / Weakest-Direction)
- **Foundational FIM / Segment Selection (NOT novel for SPADE-Calib):**
  - Maye et al. (2016, IJRR) established information-matrix dataset pruning/maintenance for online robotic self-calibration.
  - Schneider et al. (2017, ICRA; 2019, *IEEE Sensors J.*) pioneered information-theoretic selection of informative motion segments for constant-complexity VINS self-calibration.
  - Hausman et al. (2017, RA-L) and Preiss et al. (2017, RSS) formulated active observability-aware trajectory optimization.
  - Fu et al. (2020, TIM) derived minimal observability conditions for LiDAR–camera calibration under arbitrary configurations.
  - Tsai et al. (2021, ITSC) explicitly optimized sample/frame selection for target-based LiDAR–camera calibration.
  - Lv et al. (2022, T-RO) combined information-theoretic data selection with observability-aware TSVD updates for LiDAR–IMU calibration.
- **Direct 2026 Competitors:**
  - **VeriCalib** (Hu et al., Oct 2026, `arXiv:2610.28791`): Uses structured covariance propagation, **Schur-complement R/t decoupling**, and a **weakest-direction vector** (`v_max`) to actively guide calibration-board pose collection, explicitly outperforming D-, A-, and E-optimal designs by up to 30% fewer observations.
  - **FGSCalib** (Kégl & Benedek, Nov 2026, `arXiv:2611.30935`): Introduces **Diversity-Aware Frame-Pair Selection (DFPS)** for targetless foreground-segmentation LiDAR–camera calibration.

---

## 2. Direct Competitors & Overlap Assessment

| Competitor | Overlap | Why It Matters | Concrete Difference vs. SPADE-Calib |
| :--- | :---: | :--- | :--- |
| **VeriCalib (Hu et al., 2026)** | **High** | Uses Schur-complement decoupling + weakest-direction precision targeting vs. D-/A-/E-opt in LiDAR–camera calibration. | Target-based **active board pose collection**; single-modality board constraints; no monocular scale decoupling, no passive recycling of scale-excluded raw frames, no cross-modal surface→DT transfer. |
| **CMSC (Ou et al., 2024)** | **High** | Targetless monocular camera + LiDAR calibration specifically addressing low-rotation translation degeneracy. | Single cross-modality structure consistency objective; does not decouple scale-window selection from extrinsic refinement or recruit unused raw synchronized frames to compensate weak directions of 3D surface registration. |
| **Lv et al. (2022)** | **High** | Information-theoretic segment/data selection + TSVD observability awareness in continuous-time LiDAR-IMU calibration. | LiDAR–IMU (metric, no monocular scale ambiguity); discards uninformative frames permanently rather than re-tasking them to a complementary modality (2D image edge/DT). |
| **FGSCalib (Kégl & Benedek, 2026)** | **Medium–High** | Targetless frame-pair selection (DFPS) for LiDAR–camera calibration. | Diversity heuristic on foreground segmentation masks; not Fisher/weakest-direction driven and not complementary to a 3D surface registration stage. |
| **EdgeCalib (Li et al., 2024)** | **Medium–High** | Multi-frame weighted edge + Euclidean DT targetless LiDAR–camera calibration. | Accumulates edges with heuristic weights; no motion/scale coupling, no 3D surface registration degeneracy diagnosis, no complementary scene selection. |
| **Galibr (Song et al., 2024)** | **Medium** | Two-stage ground-plane init → edge refinement for targetless LiDAR–camera calibration. | Sequential heuristic init (no monocular scale problem, no observability matrix targeting, no recycling of excluded raw scenes). |
| **Wodtko et al. (2021/2022)** | **Medium** | Multi-scale monocular Hand-Eye calibration via QCQP. | Pure motion-space Hand-Eye; no 3D geometry, no scene selection, no cross-modal refinement. |
| **Maye (2016) / Schneider (2017, 2019)** | **Medium–High** (methodological) | Established FIM/entropy/D-opt selection of informative segments for calibration. | Single joint objective over one sensor pair's motion; **rules out claiming generic FIM/Schur/D-opt/E-opt segment sampling as novel.** |
| **Zhang (2016) / X-ICP (2024)** | **Medium** (methodological) | Established Hessian eigensystem degeneracy detection and localizability-aware 3D registration. | Mitigates degeneracy *inside* LiDAR registration by constraining/freezing updates; does not recruit complementary 2D camera edges from unused frames. |

---

## 3. Honest Audit of the 3 Candidate Novelty Claims

> **Explicit Disclaimers (What is NOT Novel):**
> We **must NOT** claim novelty for: (a) using a Fisher Information Matrix / Gauss-Newton Hessian for calibration observability, (b) Schur-complement marginalization of nuisance parameters or R/t decoupling (standard in BA, Maye et al. 2016, VeriCalib 2026), (c) D-optimal / E-optimal / minimum-eigenvalue / weakest-direction greedy sampling (Maye et al. 2016, Schneider et al. 2017/2019, Lv et al. 2022, VeriCalib 2026), (d) edge-to-DT cost functions (Levinson & Thrun 2013, Castorena et al. 2016, EdgeCalib 2024), or (e) multi-scale monocular Hand-Eye calibration itself (Wodtko et al. 2021/2022).

### Claim 1: Decoupling Scene Selection Objectives for Scale Estimation vs. Extrinsic Refinement
- **Overlap Level:** **Medium** (conceptually adjacent to multi-stage pipelines like Galibr 2024 and Ishikawa 2018, and single-objective selection like Schneider 2017/2019 & Lv 2022, **but no verified paper explicitly formulates decoupled observability objectives separating monocular SfM scale-stability gating from downstream 6-DoF extrinsic refinement**).
- **Honest Assessment:**
  - *Defensible?* **Yes, moderately–strongly**, provided it is empirically shown that a single unified selection criterion (or scale-stability gating alone, e.g. `HARD_T`) harms extrinsic translation observability (e.g., dropping high-rotation or geometrically rich windows due to local SfM scale drift), whereas decoupling the two objectives recovers extrinsic accuracy without degrading scale stability.
  - *Reviewer risk:* Reviewers will compare against two-stage heuristics (Galibr 2024, Ishikawa 2018) and ask whether decoupling is simply "pipeline engineering." You must frame it as an **observability trade-off discovery** (scale-stable windows and extrinsic-informative windows are *non-identical* subsets of a passive recording) backed by controlled ablations (e.g. unified vs. decoupled vs. random/uniform budgets).

### Claim 2: Reusing Raw Synchronized Scenes Unused by Scale-Constrained 3D Registration
- **Overlap Level:** **Low–Medium** (prior informative-selection papers — Maye 2016, Schneider 2017/2019, Tsai 2021, Lv 2022, FGSCalib 2026 — treat rejected/unselected frames as **permanently discarded** redundancy or noise; none were found that explicitly *recycle* raw synchronized camera–LiDAR pairs excluded from scale-dependent 3D registration into a scale-free/metric 2D image-edge refinement stage).
- **Honest Assessment:**
  - *Defensible?* **Yes — this is genuinely under-explored and practically compelling** for passive urban/highway driving logs where motion/scale gating throws away a large fraction of raw frames.
  - *Reviewer risk:* A skeptical reviewer may ask: *"If the frame pool is already recorded, why isn't this just using more data?"* The empirical proof **must** include **budget-matched controls** (same number of DT frames and same point budget: reusing *excluded* raw frames vs. sampling *only* within the surface-selected pool vs. uniform/random sampling across the full raw stream). If reusing excluded scenes only helps because `N_frames` increases, Claim 2 fails.

### Claim 3: Cross-Modal Complementary DT Scene Selection Targeting Weak Observability Directions of Surface Registration
- **Overlap Level:** **Medium** (**High** on the *generic math* of weakest-direction/Schur targeting due to VeriCalib 2026 and Lv 2022; **Low** on the *cross-modal transfer mechanism*: diagnosing weak eigenvectors of a **3D surface/plane registration** information matrix and selecting **2D camera edge / distance-transform** frames specifically to reinforce those weak directions).
- **Honest Assessment:**
  - *Defensible?* **Yes, as a *cross-modal* formulation — NOT as an OED metric.** The claim must strictly be scoped as: *"Given the weak observability subspace of 3D surface-based extrinsic registration (conditioned on the Hand-Eye/scale stage), we score candidate raw synchronized frames by their 2D edge–DT Fisher information projected onto those weak directions (cross-modal complementarity), rather than maximizing surface information or a generic global D-opt score."*
  - *Reviewer risk:* Reviewers familiar with **VeriCalib (Oct 2026)** and **X-ICP (2024)** will immediately scrutinize whether generic `E-opt`/`D-opt`/uniform DT selection achieves the same gain as weak-direction-targeted *cross-modal* DT selection. Your benchmark **must** directly compare:
    1. Uniform / random DT frame selection (10 seeds)
    2. Standalone DT D-opt / E-opt (ignoring surface registration's weak directions)
    3. Complementary surface→DT weak-direction selection (with sensitivity to regularization/weighting `alpha`)
    4. Degenerate sequences (`01`, `04`) vs. normal urban sequences (`00, 02, 05–10`)

---

## 4. Recommended Positioning Summary for Paper Writing

| Candidate Claim | Novelty Rating | Overlap | Required Proof to Survive Peer Review |
| :--- | :---: | :---: | :--- |
| 1. Decoupled scale vs. extrinsic scene selection | **Moderate** | Medium | Quantify non-overlap & observability drop caused by scale gating alone; show decoupled > unified at matched budget. |
| 2. Reusing raw synchronized scenes unused by scale-constrained 3D registration | **Moderate–High** | Low–Medium | Budget-matched ablation: `excluded-pool` vs. `surface-pool` vs. `full-raw uniform/random` at identical frame & point counts. |
| 3. Cross-modal complementary surface→DT selection targeting surface weak directions | **Moderate–High** *(cross-modal only)* | Medium (High on generic math) | Direct comparison against D-opt/E-opt standalone DT and uniform/random DT; cite VeriCalib (2026), Lv (2022), Schneider (2017/2019), Maye (2016) explicitly without overclaiming OED math. |

**Bottom Line:** Do **not** pitch SPADE-Calib's contribution as "an observability-aware / Schur-complement / weakest-direction frame selector." **VeriCalib (2026)**, **Lv et al. (2022)**, **Schneider et al. (2017/2019)**, and **Maye et al. (2016)** already occupy that mathematical territory. Instead, position the contribution squarely around the **passive, targetless, cross-modal resource-reallocation problem**: *scale-constrained monocular Hand-Eye/surface pipelines discard raw synchronized frames that are unsuitable for metric/scale-coupled 3D registration yet remain richly informative in a scale-free 2D edge–DT modality along the exact directions where 3D surface registration is weakly observed.*
