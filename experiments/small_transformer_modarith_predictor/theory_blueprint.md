# Unified Predictive Theory & Lean Gap Blueprint: Small `SoftmaxTransformer` on Modular Addition Across 5 Sampling Regimes

**Author:** Subagent D (Theory & Lean Gap Cartographer)  
**Repos Audited (read-only):** `/Users/matthieu/open-theory` (HEAD `20fa5c8`, post–Wave 7) & `/Users/matthieu/open-theory-research`  
**Target Scope:** Narrow-width (`d = O(p)`, `d_ff = O(p)`) finite-temperature RoPE `SoftmaxTransformer` (`SOTAArchs/Part1.lean`) across `WithoutReplacement`, `IID`, `SelectionBiased / Skewed`, `SymmetricLabelNoise / Contaminated`, and `MiniBatch SGD / BetaMixing`.

---

## 1. Reusable Lean Assets Inventory

Every declaration below is already verified in `open-theory` (`0 sorryAx`, 3 standard axioms) and can be imported directly without redefining any object or assumption.

### 1.1 `SoftmaxTransformer` Architecture, Exact Calculus & Existing Theorems

| File (under `formal/core/Theorems/Tasks/ModArith/`) | Exact Declaration Names | What It Gives Us (and Scope Limit) |
|---|---|---|
| `SOTAArchs/Part1.lean` | `softmaxAttnWeight`, `softmaxAttn_weights_prob`, `softmaxAttn_sharp_concentration`, `ropeRotate2D`, `ropeRotate2D_orthogonal_and_relative`, `ropeApply`, `SoftmaxTransformer`, `smtSeq`, `smtQuery`, `smtKey`, `smtValue`, `smtAttnScore`, `smtAttnOut`, `smtFFNHidden`, `smtHidden`, `smtLogits`, `smtRepFactorization`, `fourierSoftmaxTransformer`, `softmaxTransformer_internal_fourier_rep` | Canonical 9-matrix finite-temperature RoPE Transformer + exact `β = 1` Fourier witness (`d = 2p, d_ff = 2p`, unbalanced norms; uses `WQ = WK = e₀ e₀ᵀ`, `WV = I`, `W_res` subtracting `2k mod p`). |
| `ExpandedMaster/Part2.lean` | `SmtTrainableParams`, `mkSoftmaxTransformer`, `smtEmpCELoss`, `setSmtE`..`setSmtU`, `IsExactSmtJointGrad`, `smtJointGDStep`, `smtJointGDTrajectory`, `isotropicSmtInit`, `SmtJointGDRegime`, `smtJointGDRegimeRegion`, `smtJointGDConclusion`, `openClaim_softmaxTransformer_jointAttentionGD` (`oc.ma.softmax_transformer_joint_gd`) | Locked canonical 9-matrix exact gradient oracle, joint WD-GD trajectory, isotropic init, and open claim specification. |
| `SoftmaxTransformerJointGDResolution/Part1.lean` | `sqSum`, `coordGrad`, `coordGD`, `ridge`, `coordGrad_ridge`, `weightedSq`, `sum_weighted_mul_coordGrad_eq_zero`, `weightedSq_coordGD_succ`, `weightedSq_tendsto_zero`, `SmtIdx` (`iE`, `iQ`, `iK`, `iV`, `iG`, `iUp`, `iD`, `iR`, `iU`), `flat`, `unflat`, `netOf`, `smtLoss`, `contDiff_smtLogits`, `contDiff_smtLoss`, `exactGrad_eq`, `trajectory_eq`, `ropeApply_scale`, `SmtBal` (5 constructors), `balWeight`, `smtLogits_balWeight_invariant`, `smtLoss_balWeight_invariant` | Complete smooth coordinate-GD machinery, **discrete Noether balance recursion** (`weightedSq_coordGD_succ`), asymptotic balance (`weightedSq_tendsto_zero` for ANY generator with `|w i| ≤ 1`), and 5 of the 6 exact scaling symmetries. |
| `SoftmaxTransformerJointGDResolution/Part2.lean` & `Part4.lean` & umbrella | `smtWeights`, `smtSqNorm`, `smtRegLoss`, `SmtStationary`, `SmtBalanced`, `smtJointGD_highProb_stationary_balanced`, `smtJointGDStationaryBalancedFamily`, `soloWeights`, `smtLogits_soloWeights`, `soloWeights_recovers`, `smtJointGDNormalFormFamily`, `smtJointGDUntrainedNoGoFamily`, `openClaim_holds_iff_canonical` | High-prob `ε`-stationarity + 5-symmetry `ε`-balance for all `β, rope, wd > 0`; 1-frequency exact solution (`d ≥ 4, d_ff ≥ 2`) with `WQ = WK = 0`; reduction of `oc.ma.softmax_transformer_joint_gd` to `smtJointGDCanonicalConclusion`. |
| `SoftmaxTransformerPlateauEscapeAllN.lean` | `smtJointGDPlateauEscapeAllN`, `smtJointGDPlateauEscapeAllNFamily`, `smtJointGDPlateauEscapeAllNIndexed_strictlyDominates` | High-prob strict escape `smtRegLoss ≤ log p - κ` for all `1 ≤ n < p²` (uses `jitteredZeroMeanLaw`, not symmetric). |
| `SoftmaxTransformerBelowPlateauNoGoAllN.lean` & `SoftmaxTransformerRankRSaddle.lean` | `InRank1ResidualSubspace`, `smtJointGD_belowPlateau_balanced_stationary_nogo_all_n`, `smtRegLoss_rank1_additive_fullTable_ge_log`, `IsRealizableRelabelSample`, `missingZeroData`, `trapVec`, `smtJointGD_belowPlateau_trap_hessian_psd_nogo` | Exact stationary, exact 5-balanced rank-1 residual traps below `log p` with `popZeroOneErr ≥ 1 - 2/p`; on missing-class `n = p(p-1)` (`missingZeroData`), the trap is **Hessian-PSD** (refutes naive strict-saddle escape on skewed/unbalanced label marginals). |
| `SoftmaxTransformerStratifiedLabelRepair.lean` | `empCE_constLogit_ge_minEntropy`, constant-logit lower bound `log p - log(1 + p * δ_bal) ≤ smtEmpCELoss` | Eliminates all constant-logit / `trapVec` stationary traps whenever empirical label TV `δ_bal` satisfies `log(1 + p δ_bal) < κ`. |
| `SoftmaxTransformerSymmetricDynamics/` & `SoftmaxTransformerSymmetricFullTable/` | `JetBd`, `smtLogitAmp`, `smtLogitRate`, `smtGradLipConst`, `smtLogits_jetBd`, `smtJointGD_zero_overshoot_descent`, `rademacherLaw`, `rademacher_breaks_rank1_trap_ae`, `SmtSymFullTableWidth`, `smtJointGD_rademacher_fullTable_zeroErr` | **Reusable at narrow `d = O(p)`**: `JetBd`, `smtGradLipConst` (independent of `p` and data!), `smtJointGD_zero_overshoot_descent`, and `rademacher_breaks_rank1_trap_ae`. **What breaks at narrow width**: `SmtSymFullTableWidth` (`d ≥ 2⁴⁸ (7/δ)² p²⁰`, `d_ff ≥ 2⁶⁰ (7/δ)(1+|β|)⁴ p⁴ d¹¹`) is purely an artifact of the **lazy/NTK random-feature linearization** (`scaledCompDir` moves `W_down`/`U` inside the frozen-feature ball `eNorm(y - x) ≤ r σ` so the quadratic FFN random features approximate an arbitrary symmetric table without feature learning). At narrow `d = O(p)` this lazy ball contains no interpolating solution and cannot generalize on `n < p²`; feature learning + WD Riemannian/macroscopic dynamics are required instead. |

### 1.2 Canonical Sampling, Noise, Mixing & Optimizer Assets (Zero Duplication Required)

| File | Exact Declaration Names | Role in Unified Theory |
|---|---|---|
| `ProblemSpace/Assumptions/World/Sampling.lean` | `labelled`, `IID`, `IdenticalMarginals`, `AvgMarginalConsistent`, `Independent`, `FixedDesign`, `WithoutReplacement`, `Exchangeable`, `Contaminated`, `Shifted`, `MarkovChain`, `MDependent`, `Stratified`, `empirical`, `Bootstrap`, `CovariateShift`, `SelectionBiased`, **`GuardedWithoutReplacement`**, **`GuardedContaminated`**, **`GuardedSelectionBiased`**, `IsotropicNoise`, `SubGaussianNoise`, `StreamIID` | Canonical Layer-2 sampling spine. Every new Transformer-sampling region must target these exact guarded predicates. |
| `ProblemSpace/Assumptions/World/Task.lean` | `Deterministic`, **`SymmetricLabelNoise`**, **`GuardedSymmetricLabelNoise`**, `symmetricLabelNoise_mixture_apply_singleton`, `GuardedSymmetricLabelNoise.tvDist_dirac_le`, `GuardedSymmetricLabelNoise.kernelTaskDist_le` | Canonical label-noise kernel `κ(x) = (1-η) δ_{f(x)} + η Unif(Y)`. |
| `ProblemSpace/Assumptions/Tasks/ModArith.lean` | `addTarget`, `addTask`, `relabelTarget`, `relabelTask`, `relabelHypothesisClass`, `exactRegion`, `exactIIDRegion`, **`relabelRegion`**, **`relabelIIDRegion`**, `exactRegion_subset_relabelRegion`, `relabelRegion_wellPosedWitnessed`, `relabelIIDRegion_wellPosedWitnessed` | Canonical Task-1 regions (`BatchRegion`) and Tier-A `WellPosedWitnessed` certificates. |
| `Theorems/Tasks/ModArith/RelabelledModAddSampling/Part5..Part6.lean` | `relabelContaminatedRegion`, `relabelSelectionBiasedRegion`, `relabelIIDRecoveryFamily`, `relabelContaminatedRecoveryFamily`, `relabelSelectionBiasedRecoveryFamily`, `relabelSelectionBiased_c1_dominates_iid`, `iid_minimax_exact_recovery_lower_bound`, `withoutReplacement_minimax_exact_recovery_lower_bound` | Exact info-theoretic `Θ(p log p)` WoR/IID, `Θ((p/c) log p)` selection-biased, and Huber-contaminated recovery regions & lower bounds. |
| `Theorems/Tasks/ModArith/Task2TightAndNoise/Part6.lean` | `task2_symLabelNoise_exact_excessRisk`, `task2_symLabelNoise_erm_pac_bound`, `task2_symLabelNoise_leCam_lower_bound` (instantiating `Theorems.{Limits,Generalization}.SymmetricLabelNoise`) | Exact `(1 - η)` excess-risk shrinkage and `Ω(η / (1-η)²)` noise-dependent sample complexity. |
| `Theorems/Generalization/ExpandedAssumptions/Part3.lean` & `ModArith/ExpandedAssumptions/Part2.lean` | `blockSubsample`, **`BlockIndependent`**, **`BetaMixing`**, `BlockIndependent.betaMixing_zero`, `blockIndependent_of_iid`, `task1_betaMixing_pac_bound`, `task1_betaMixing_exact_recovery_bound` | Dependent / Markov / sequential mini-batch sampling via effective sample size `n_eff = n / τ` and TV mixing error `β`. |
| `Theorems/Tasks/ModArith/SGDMomentumAndBridge.lean` | `sgdVarRec`, `modArith_spectral_sgd_exact_variance_identity`, `modArith_spectral_sgd_expectation_step`, `modArith_spectral_sgd_noise_floor_le` | Exact `L²` orthogonality step and closed-form mini-batch variance floor `η²(σ²/B)/(r(2-r))`. |
| `Theorems/Tasks/ModArith/SubsampledFeatureOptimalDesign.lean` & `SubsampledOptimalDesignConstLR.lean` | `FeatureSolved`, `s1_to_s10_complete_classification`, `equal_scale_S9_vs_S10_genuine_pareto_frontier` | S1–S10 benchmark recipes & optimal-design comparison framework (currently `GLUNet`-only, dense `n ≥ (63/64) p²`, wide `m = O(p⁶..p¹⁰)`). |

### 1.3 Wave 7 Realistic-Width Mathematical Tools (`20fa5c8`)

| File | Exact Declaration Names | Direct Reuse vs. Required Lift |
|---|---|---|
| `MathlibExt/Harmonics/AbelianDualCertificate/{Core,Recovery,Probabilistic}.lean` + `Theorems/Representation/SparseGroupFourierRecovery.lean` | `CompleteUnitaryDual`, `zmodCompleteDual`, `fourier3D`, `fourier3D_inversion`, `fourier3D_plancherel`, `targetTensor3D`, `classCount`, `dualCert3D`, `diagSupport3D`, `dualCert3D_fourier_fiber_formula`, `dualCert3D_fourier_on_diag`, `offDiagBias3D` (`μ₃(S)`), `fourierL1Norm3D`, `offDiagL1Norm3D`, `sparse_fourier_l1_exact_recovery`, `sparse_fourier_l1_exact_uniqueness`, `bernoulliProductMeasure`, `bernoulliProduct_weightedSum_tail`, `zmod_sparse_fourier_sample_complexity` | **Direct reuse**: `fourier3D_plancherel` closes W7.3's `err_sub` seam; `sparse_fourier_l1_exact_recovery` certifies global Fourier-`ℓ₁` optimality for `μ₃(S) < 1`; `bernoulliProduct_weightedSum_tail` gives high-prob `μ₂(S)` and `μ₃(S)` concentration. **Needed lift**: bridge `bernoulliProductMeasure` to `GuardedWithoutReplacement`, `IID`, `GuardedSelectionBiased`, and `BetaMixing`, and define 2D coherence `μ₂(S)` (or weighted `μ₂(ν_S)`). |
| `MathlibExt/Geometry/SubmanifoldWD.lean` + `Theorems/Optimization/RiemannianZeroLossFlow.lean` | `zeroLossFiber`, `tangentSpace`, `tangentProj`, `wdEnergy`, `IsRiemannianWDFlow`, `IsRiemannianCritical`, `riemannianWDFlow_invariant`, `riemannianWDFlow_lyapunov_descent`, `riemannianWDFlow_stationarity_rate`, `riemannianCritical_iff_exists_multiplier`, `kkt_directional_energy_eq`, `multilinear_kkt_automatic_balance`, `sum_multilinear_kkt_per_unit_balance`, `riemannian_morseBott_sublevel_contraction`, `flowAlgorithm_riemannianWDFlow_invariant_and_descent` | **Direct reuse**: `riemannianWDFlow_*`, `kkt_directional_energy_eq`, `riemannian_morseBott_sublevel_contraction` work verbatim for `SoftmaxTransformer`! **Needed lift**: `multilinear_kkt_automatic_balance` assumes equal-weight multilinear blocks `(1, …, 1)`; `SoftmaxTransformer` needs a ~60-line **weighted-homogeneous Euler KKT lemma** (`weightedHomog_kkt_balance` with weights `(2, 2, 1, 1, 1, 1)` for FFN + `(1, 1, 1, 1)` for residual). |
| `Theorems/Tasks/ModArith/GLURiemannianVariationalLaw/Part1..Part4.lean` | `centeredOneHot`, `centeredOneHot_norm_sq`, `threePhaseFourierGLU`, `am_gm_three_rpow`, `gluNet_rank1_memorizing_sqSum_lower_bound`, `gluConstraintMap`, `threePhaseFourierGLU_is_riemannianCritical_fullTable` | Exact blueprint for `SoftmaxTransformerRiemannianVariationalLaw` (see §3). |
| `MathlibExt/ODE/PerturbedMacroFlow/Part1..Part3.lean` + `Theorems/Optimization/SparsePerturbedBifurcationFlow.lean` + `Theorems/Tasks/ModArith/SparseGLUMacroODE/` | `ge_of_deriv_pos_on_boundary_of_ge`, `le_of_deriv_neg_on_boundary_of_le`, `cubicSaddleNodeCrit`, `cubic_saddle_node_collapse`, `coupled_sparse_cubic_trapping_and_convergence`, `adaptivePrecond`, `nonlinear_adaptive_escape_vs_euclidean`, `gluSparseMSELoss`, `gluSubsamplePerturb`, `gluSubsamplePerturb_eq_indicator_sum` | **Direct reuse**: boundary barriers & adaptive preconditioner. **Needed lift**: (i) generalize `PerturbedMacroFlow` from degree `D = 3` (`r²(M - r³)`) to **general degree `D ≥ 3`** (`r^{D-1}(M - r^D)`, specifically `D = 8` for `SoftmaxTransformer`); (ii) close the **`err_sub` seam** by proving the ODE inequalities directly from `coordGrad` via `fourier3D_plancherel` + `μ₂(S)`. |
| `Theorems/Tasks/ModArith/SmoothSiLUJetPerturbation.lean` | `smoothSiLU_hasJet2`, `smoothSiLU_taylor2_global_bound` (`|smoothSiLU x - (x/2 + x²/4)| ≤ x⁴/48`), `smoothSiLU_four_sign_bilinear_polarization` | Directly transfers our bilinear-FFN `SoftmaxTransformer` theory to SwiGLU / SiLU-gated Transformer FFNs at small-to-moderate hidden scale (`O(‖o‖⁴/48)` perturbation). |

### 1.4 Existing Empirical Harness Audit (`open-theory-research/experiments/`)

- `predictive_bridge_validation/run_predictive_suite.py`: validates B2 Grey-Box Bridge, L0.6 chains, L0.7 MPNNs, and L3.3 Zipfian/Dobrushin mixing — **no ModArith Transformer predictor**.
- `gpu_scale_validation/run_wave123_nonlinear_dynamics_and_l2_gpu.py` (`lines 628-758`): **already provides `ExactLeanSoftmaxTransformer`** (exact float64 PyTorch mirror of `SOTAArchs/Part1.lean:333-410`, including `R1` RoPE buffer, `balance_residuals()` for the 5 `SmtBal` laws, and `to_torchlean_pair_module()` for bit-exact `torchlean.verify`).
- `gpu_scale_validation/run_wave6_feature_emergence_and_optimal_design.py` (`lines 878-920`): ran `ExactLean9MatRoPESMT` ONLY on **full table `n = p²`** (`p ∈ {5, 7}`, `d ∈ {16, 24}`, `d_ff ∈ {48, 72}`, `σ = 0.25`, `wd = 1e-5`, plain GD) and hit 6/6 exact `popZeroOneErr = 0`.
- **Key limitations to fix in Phase 2**: (1) `balance_residuals()` omits the **6th `ffnDown` symmetry** (§3.1); (2) no subsampled multi-regime sampling suite (`WoR`, `IID`, `Skewed/Zipfian`, `LabelNoise/Contaminated`, `MiniBatch SGD`); (3) no measurement of the sufficient statistics `(α_eff, μ₂(S), μ₃(S), c_min, c_max, d_max, δ_bal, η_noise, σ_B²)` or quantitative ODE-vs-training comparison.

---

## 2. Unified Sampling Sufficient-Statistics Map

Every dataset law `S` on `(ZMod p × ZMod p) × ZMod p` — paired with an empirical weighting $\nu_S(a, b) := \frac{1}{n} \sum_{i=1}^n \mathbf{1}_{x_i = (a,b)}$ (support $S_{\text{supp}} = \text{supp}(\nu_S) \subseteq \mathbb{Z}_p^2$) and training mini-batch protocol — reduces to the **unified sufficient-statistics vector**:
$$\mathcal{S} = \Big(\alpha_{\text{eff}},\; \mu_2(\nu_S),\; \mu_3(S_{\text{supp}}),\; c_{\min}(S_{\text{supp}}),\; \eta_{\text{noise}},\; \sigma_B^2\Big)$$
with auxiliary skew/imbalance observables $(c_{\max}(\nu_S),\, d_{\max}(\nu_S),\, \delta_{\text{bal}}(\nu_S))$ defined directly from existing Lean objects:
- **Effective support fraction:** $\alpha_{\text{eff}} := |S_{\text{supp}}| / p^2 \in (0, 1]$ (with $\alpha_{\text{nom}} := n / p^2$).
- **2D Sampling Fourier Coherence (governs macroscopic ODE perturbation `err_sub`):**
  $$\mu_2(\nu_S) := \max_{(q_1, q_2) \in \mathbb{Z}_p^2 \setminus \{(0,0)\}} \left|\sum_{a, b \in \mathbb{Z}_p} \left(\nu_S(a,b) - \frac{1}{p^2}\right) \chi_{q_1}(-a)\chi_{q_2}(-b)\right| = \max_{(q_1,q_2)\neq (0,0)} \left|\widehat{\nu_S}(q_1, q_2)\right|.$$
  *(For unweighted `WithoutReplacement` of size $n = \alpha p^2$, $\mu_2(\mathbf{1}_S - \alpha) := \alpha \, \mu_2(\nu_S) = \max_{(q_1,q_2)\neq(0,0)} \frac{1}{p^2}|\widehat{\mathbf{1}_S}(q_1, q_2)|$.)*
- **3D Class-Normalized Dual-Certificate Bias (governs global Fourier-`ℓ₁` exact recovery):**
  `μ₃(S) := offDiagBias3D (zmodCompleteDual p) S_supp` (`AbelianDualCertificate/Recovery.lean:32`).
- **Sum-Class & Token-Degree Coverage (govern feasibility, memorizer norm & trap elimination):**
  `c_min(S) := min_{s : ZMod p} classCount S_supp s`, `c_max(ν_S) := n · max_s ν_S({a+b=s})`, `d_max(ν_S) := (n/2) · max_a (ν_S({x.1=a}) + ν_S({x.2=a}))`, and label-marginal TV `δ_bal := tvDist (empLabelLaw) (uniformOn Set.univ)` (`SoftmaxTransformerStratifiedLabelRepair.lean`).
- **Clean-Signal Shrinkage / Noise Rate `η_noise ∈ [0, 1)`** and **Mini-Batch Gradient Variance `σ_B² ≥ 0`**.

### Exact Regime-by-Regime Reduction Table

| # | Sampling Regime (Exact Lean Predicate) | $\alpha_{\text{eff}}$ | $\mu_2(\nu_S)$ (ODE Perturbation) | $\mu_3(S_{\text{supp}})$ (3D Dual Cert) | $c_{\min}(S_{\text{supp}})$ & $(c_{\max}, d_{\max})$ | $\eta_{\text{noise}}$ | $\sigma_B^2$ | Key Quantitative Signature vs. WoR |
|---|---|---|---|---|---|---|---|---|
| **1** | **Without Replacement** `Sampling.GuardedWithoutReplacement (relabelTask π) S` (`relabelRegion`) | $\alpha = \frac{n}{p^2}$ | $O\!\left(\sqrt{\frac{(1-\alpha)\log(p/\delta)}{\alpha p^2}}\right)$ (exact $0$ at $\alpha=1$) | $O\!\left(\sqrt{\frac{(1-\alpha)\log(p/\delta)}{\alpha p}}\right) < 1$ for $n \gtrsim p \log \frac{p}{\delta}$ | $c_{\min} \ge \frac{1}{2}\alpha p$; $c_{\max}, d_{\max} = (1+o(1))\alpha p$ | $0$ | $0$ | Sharpest concentration via finite-population factor $(1-\alpha)$; zero perturbation at $n = p^2$. |
| **2** | **IID (With Replacement)** `Sampling.IID s.world.dataLaw S` (`relabelIIDRegion`) | $1 - (1 - \frac{1}{p^2})^n \approx 1 - e^{-\alpha_{\text{nom}}}$ | $O\!\left(\sqrt{\frac{\log(p/\delta)}{n}}\right)$ (no $(1-\alpha)$ cancellation!) | $O\!\left(\sqrt{\frac{\log(p/\delta)}{\alpha_{\text{eff}} p}}\right)$ | $c_{\min} \approx \alpha_{\text{eff}} p$; duplicate weight variance $\frac{1}{n p^2}$ | $0$ | $0$ | **Coupon-collector penalty:** at $n = p^2$, $\alpha_{\text{eff}} \approx 1 - e^{-1} \approx 0.632$, so unseen pairs persist and grokking still happens at $n = p^2$; lower $\alpha_{\text{eff}}$ delays grokking vs. WoR at equal $n$. |
| **3** | **Skewed / Structured** `Sampling.GuardedSelectionBiased (iidExampleLaw p π) sel S` (`relabelSelectionBiasedRegion ... c`) | $\ge c(1 - e^{-\alpha_{\text{nom}}})$, $n_{\text{eff}} = \frac{n}{\mathbb{E}[w^2]}$ | **Deterministic floor** $\mu_2(w) + O\!\left(\sqrt{\frac{\mathbb{E}[w^2]\log(p/\delta)}{n}}\right)$ | $< 1$ whenever $n \gtrsim \frac{p}{c}\log\frac{p}{\delta}$ (auto-reweighted by $1/c_s$!) | $c_{\min} \gtrsim c \frac{n}{p}$; **$c_{\max}, d_{\max} \approx w_{\max} \frac{n}{p}$** | $0$ | $0$ | **Double hit:** (i) nonzero population bias floor $\mu_2(w) > 0$ drives persistent off-diagonal energy $E_{\text{floor}}$; (ii) inflated $c_{\max}, d_{\max}$ **lowers memorizer norm** by $(c_{\max}^{1/8} d_{\max}^{1/4})^{-1}$, making memorization cheaper! If $c_{\min} = 0$ (missing class), `trapVec` Hessian-PSD trap activates. |
| **4** | **Label Noise / Contaminated** `Task.GuardedSymmetricLabelNoise κ (relabelTarget π) η` & `Sampling.GuardedContaminated ρ Q ε S` (`relabelContaminatedRegion`) | Clean weight $(1 - \eta)\alpha_{\text{eff}}$ | $\mu_2(\nu_S)$ + label-noise Fourier projection $\mu_{\text{noise}} = O\!\left(\sqrt{\frac{\eta \log(p/\delta)}{\alpha_{\text{eff}} p^2}}\right)$ (or $\le \varepsilon$ adversarial) | Same support $\mu_3(S_{\text{supp}})$; noisy dual cert needs $\frac{\mu_3 + \text{noise}}{1-\eta} < 1$ | Same support counts; clean class margin shrinks by $(1 - \eta)$ | $\eta$ (sym) or $\varepsilon$ (Huber) | Irreducible $\Sigma_{\text{label}}(\eta) \propto \eta(1-\eta)$ if mini-batch | **Exact target shrinkage:** $\mathbb{E}[y \mid x] = (1-\eta) F^*(x)$ shrinks `M_eff = (1-η) M`, lowering $\lambda_{\text{crit}}$ by **$(1-\eta)^{7/4}$** for SMT (`(1-η)^{4/3}` for GLU) and shrinking the Goldilocks WD window to `[λ_no-mem(η), λ_crit(α, η)]`. |
| **5** | **Mini-Batch SGD / Dependent** `Sampling.Bootstrap pool S` & `ExpandedAssumptions.BetaMixing ρ τ hτ β S` | $\alpha_{\text{eff}} = \frac{\lfloor n / \tau \rfloor}{p^2}$ (for $\beta$-mixing); $\alpha$ (for mini-batch on $S$) | $\mu_2(\nu_S)$ (for $S$), + TV shift $+\beta$ on $\tau$-spaced blocks | $\mu_3(S_{\text{supp}})$ + failure prob $+\beta$ (`task1_betaMixing_exact_recovery_bound`) | $c_{\min} \ge \frac{1}{2} \alpha_{\text{eff}} p$ (w.p. $\ge 1 - \delta - \beta$) | $0$ (or $\eta$ if combined) | $\frac{1}{B}(1 - \frac{B}{n})\Sigma_{\text{emp}}(\theta)$ (WoR) or $\frac{1}{B}\Sigma_{\text{emp}}(\theta)$ (Bootstrap) | **Dual role of $\sigma_B^2$:** (i) raises off-diagonal energy floor to $E_{\text{floor}} = \frac{\mu_2 B_{\text{sub}} + \eta_{\text{lr}} \sigma_B^2}{2 \lambda}$ (noise heating); (ii) kicks trajectories off the ultra-flat $r^7$ saddle near small init and adds implicit trace-variance regularization $\frac{\eta_{\text{lr}}}{4B}\text{tr}(\Sigma_{\text{emp}})$. |

---

## 3. Transformer Euler / Riemannian Variational Reduction

### 3.1 Exact 6-Symmetry Conservation Laws & True Homogeneity Order (**Degree 8**, NOT Degree 6!)

Audit of `SoftmaxTransformerJointGDResolution/Part1.lean:529-558` & `Part2.lean:54-67` reveals **5 proved scaling symmetries** (`queryKey`, `gateUp`, `unembed`, `valueReadout`, `embedAttn`) plus **1 missing exact per-neuron scaling symmetry** that completes the diagonal symmetry algebra:

- **6th Symmetry (`SmtBal.ffnDown (j : Fin d_ff)`):** generator weight $w = +\frac{1}{2}$ on `iG j t`, $+\frac{1}{2}$ on `iUp j t`, $-1$ on `iD t j` (satisfies $|w_i| \le 1$, so `weightedSq_tendsto_zero` applies immediately!).
  - Scaling $(W_{\text{gate}}[j,:], W_{\text{up}}[j,:], W_{\text{down}}[:,j]) \mapsto (e^{s/2} W_{\text{gate}}[j,:], e^{s/2} W_{\text{up}}[j,:], e^{-s} W_{\text{down}}[:,j])$ leaves `smtFFNHidden j * W_down t j` and hence `smtLogits` **identically invariant** at every finite temperature $\beta$ and any RoPE angles!
  - Combining `gateUp j` and `ffnDown j` forces exact 3-way per-neuron FFN equality at every stationary / Riemannian KKT point:
    $$\|W_{\text{gate}}[j, :]\|_2^2 = \|W_{\text{up}}[j, :]\|_2^2 = \|W_{\text{down}}[:, j]\|_2^2 \qquad \forall j \in \operatorname{Fin} d_{\text{ff}}.$$

Let $q := \|W_Q\|_F^2 = \|W_K\|_F^2$, $g := \|W_{\text{gate}}\|_F^2 = \|W_{\text{up}}\|_F^2 = \|W_{\text{down}}\|_F^2$, and $r := \|W_{\text{res}}\|_F^2$. Then **all 9 matrix energies** are locked by the 6 symmetries:
$$\|E\|_F^2 = 2q + 2g + r, \quad \|W_Q\|_F^2 = \|W_K\|_F^2 = q, \quad \|W_V\|_F^2 = 2g + r, \quad \|W_{\text{gate}}\|_F^2 = \|W_{\text{up}}\|_F^2 = \|W_{\text{down}}\|_F^2 = g, \quad \|W_{\text{res}}\|_F^2 = r, \quad \|U\|_F^2 = g + r,$$
$$\Longrightarrow \qquad \|\theta\|_F^2 = 4q + 8g + 4r.$$

**Critical Homogeneity Correction (6 active matrices $\neq$ degree 6!):**
- On the **pure-FFN uniform-attention path** ($W_Q = W_K = 0$, $W_{\text{res}} = 0$), `smtAttnOut = (WV E_a + WV E_b)/2` enters `smtFFNHidden = (W_gate · o) ⊙ (W_up · o)` **twice**. Thus the 6 active matrices `(E, WV, W_gate, W_up, W_down, U)` have partial homogeneity degrees **`(2, 2, 1, 1, 1, 1)`** — which sum to **total Euler degree $D_{\text{FFN}} = 8$** (matching the exact `2 : 2 : 1 : 1 : 1 : 1` energy ratio `‖θ‖² = 8g`)!
- On the **residual path** $U W_{\text{res}} W_V (\frac{E_a + E_b}{2})$, the 4 active matrices `(E, WV, W_res, U)` have degrees **`(1, 1, 1, 1)`**, total **Euler degree $D_{\text{res}} = 4$** (`4r`).
- On the **attention-score path** $\beta \langle W_Q E_a, R(j) W_K E_b\rangle$, the score is non-homogeneous inside `Real.exp`, yet `queryKey` + `embedAttn` still enforce exact $4q$ overhead (and any uniform-attention global minimizer sets $W_Q = W_K = 0$, i.e. $q = 0$, saving $4q$ energy!).

### 3.2 Weighted-Homogeneous Riemannian KKT Law on Zero-Loss Submanifolds $\mathcal{M}_S$

On the zero-loss fiber $\mathcal{M}_S = \{\theta : \Phi_S(\theta) = y_S\}$ (`SubmanifoldWD.zeroLossFiber`), splitting $\Phi_S = \Phi_S^{\text{FFN}} + \Phi_S^{\text{res}}$ and applying `kkt_directional_energy_eq` (`SubmanifoldWD.lean`) along the coordinate-block Euler vectors proves that at **every** Riemannian critical point $\theta = J_S(\theta)^\dagger \Lambda$:
1. $g = \|W_{\text{down}}\|_F^2 = \|W_{\text{gate}}\|_F^2 = \|W_{\text{up}}\|_F^2 = \langle \Lambda, \Phi_S^{\text{FFN}}(\theta) \rangle$;
2. $r = \|W_{\text{res}}\|_F^2 = \langle \Lambda, \Phi_S^{\text{res}}(\theta) \rangle$;
3. $\|U\|_F^2 = g + r = \langle \Lambda, y_S \rangle$;
4. $\|W_V\|_F^2 = 2g + r = 2\langle \Lambda, \Phi_S^{\text{FFN}}(\theta) \rangle + \langle \Lambda, \Phi_S^{\text{res}}(\theta) \rangle$;
5. $\|E\|_F^2 = 2q + 2g + r$, and **exact total Euler energy identity**:
   $$\|\theta\|_F^2 = 4 \|W_Q\|_F^2 + 8 \langle \Lambda, \Phi_S^{\text{FFN}}(\theta) \rangle + 4 \langle \Lambda, \Phi_S^{\text{res}}(\theta) \rangle.$$
   (With $W_Q = W_K = 0, W_{\text{res}} = 0$: $\|\theta\|_F^2 = 8 \langle \Lambda, y_S \rangle$, lifting `GLUNet`'s `3 * ⟪Λ, y_S⟫` cleanly to `8 * ⟪Λ, y_S⟫`!)

### 3.3 Exact Minimum-Norm Narrow Balanced Fourier `SoftmaxTransformer` (`d = p - 1 ≤ 2p`, `d_ff = p - 1 ≤ 2p`)

Unlike `GLUNet` (which needs 3 phase-shifted neurons per frequency pair, `m = 3(p-1)/2`, because real symmetric CP-rank of $\cos(\alpha+\beta-\gamma)$ is 3), `SoftmaxTransformer` has `W_down` and only needs **2 FFN neurons per positive frequency pair** $k \in \{1, \dots, K\}$, $K = (p-1)/2$, hence **active width only `d = p - 1`, `d_ff = p - 1`** (zero-padded into any `d ≥ 2p, d_ff ≥ 2p` at zero energy cost!):

For each frequency pair $k \in \{1, \dots, K\}$ (odd prime $p \ge 3$) with $x_k = \frac{\cos \alpha_k + \cos \beta_k}{2}$, $y_k = \frac{\sin \alpha_k + \sin \beta_k}{2}$:
- $W_Q = W_K = 0$ (uniform softmax weights $(1/2, 1/2)$ for **every** finite $\beta$ and **every** `ropeAngles`!).
- $E[a, (k, 0)] = s_E \cos \alpha_k(a)$, $E[a, (k, 1)] = s_E \sin \alpha_k(a)$ (per-column sq-norm $A := \frac{p}{2} s_E^2$).
- $W_V = s_V I_{p-1}$ on active coords (per-row/col sq-norm $B := s_V^2$).
- $W_{\text{gate}}^{(k)} = s_G \begin{pmatrix} 1/\sqrt{2} & 1/\sqrt{2} \\ 1 & 0 \end{pmatrix}$, $W_{\text{up}}^{(k)} = s_G \begin{pmatrix} 1/\sqrt{2} & -1/\sqrt{2} \\ 0 & 1 \end{pmatrix}$:
  - **Row norms** of BOTH neurons equal $G := s_G^2$ (exact `gateUp`!).
  - **Column-sum norms** (`‖W_gate[:,t]‖² + ‖W_up[:,t]‖²`) equal $\frac{3}{2}G + \frac{1}{2}G = 2G$ for **both** $t = (k,0)$ and $t = (k,1)$ (exact `valueReadout`!).
  - **Outputs** have the **exact same coefficient $\frac{1}{4}$**:
    $$f_{k,0} = \frac{s_G^2 s_V^2 s_E^2}{4}\Big(\cos(\alpha_k + \beta_k) + x_{2k}\Big), \qquad f_{k,1} = \frac{s_G^2 s_V^2 s_E^2}{4}\Big(\sin(\alpha_k + \beta_k) + y_{2k}\Big).$$
- $W_{\text{down}} = s_D I_{p-1}$ (per-row/col sq-norm $D := s_D^2$).
- $W_{\text{res}}$: signed permutation matrix times $-s_R$ mapping frequency $2k \bmod p \mapsto k$ (bijection on $\{1,\dots,K\}$ for odd prime $p$; per-row/col sq-norm $R := s_R^2$), cancelling $(x_{2k}, y_{2k})$ identically!
- $U[c, (k, 0)] = s_U \cos \alpha_k(c)$, $U[c, (k, 1)] = s_U \sin \alpha_k(c)$ (per-column sq-norm $C := \frac{p}{2} s_U^2$).

**Exact Interpolation Constraints (`smtLogits = centeredOneHot p (relabelTarget π x)`):**
$$A^2 B^2 G^2 D C = 8 p \qquad \text{(cross-term = } \tfrac{2}{p}\text{)}, \qquad A B R C = 1 \qquad \text{(exact } W_{\text{res}} \text{ self-term cancellation)}.$$

**Exact 6-Symmetry Balanced KKT Minimizer & Closed-Form Energy:**
Imposing all 6 balance equations ($D = G$, $C = G + R$, $A = B = 2G + R$) reduces the system to the unique positive root $t_* = R_*/G_*$ of the cubic:
$$t_*^2 (1 + t_*) = \frac{1}{8 p} \quad \Longrightarrow \quad t_* \sim (8p)^{-1/2}, \qquad G_* = \left(\frac{8p\, t_*}{(2 + t_*)^2}\right)^{1/4} \sim \left(\frac{p}{2}\right)^{1/8}, \qquad R_* = t_* G_* \sim \frac{1}{4(p/2)^{3/8}}.$$
- **Exact KKT Multiplier on Full Table:** Define $H^{\text{self}}(a,b,c) := \frac{1}{2}\big((\mathbf{1}_{c=2a} - \tfrac{1}{p}) + (\mathbf{1}_{c=2b} - \tfrac{1}{p})\big)$, so $\Phi^{\text{FFN}} = F^* + H^{\text{self}}$ and $\Phi^{\text{res}} = -H^{\text{self}}$. Since $a \mapsto 2a$ is a bijection on $\mathbb{Z}_p$, $\langle F^*, H^{\text{self}} \rangle = 0$ and $\|H^{\text{self}}\|_2^2 = \frac{p(p-1)}{2}$ while $\|F^*\|_2^2 = p(p-1)$. Hence the exact full-table Riemannian KKT multiplier has **two orthogonal components**:
  $$\Lambda_* = \frac{G_* + R_*}{p} F^* - \frac{2 R_*}{p} H^{\text{self}},$$
  satisfying $\langle \Lambda_*, \Phi^{\text{res}} \rangle = (p-1) R_*$, $\langle \Lambda_*, \Phi^{\text{FFN}} \rangle = (p-1) G_*$, $\langle \Lambda_*, F^* \rangle = (p-1)(G_* + R_*)$, and `x★ = J(x★)† Λ_*`!
- **Simple Closed-Form Upper-Bound Construction (zero cubic root needed in Lean!):** setting $G_0 = D_0 = C_0 = (p/2)^{1/8}$, $A_0 = B_0 = 2 G_0$, $R_0 = \frac{1}{4 G_0^3}$ satisfies BOTH constraints **identically** with total squared Frobenius norm:
  $$\|\theta_{\text{Fourier}}^{\text{SMT}}\|_F^2 = (p - 1)\left(8\left(\frac{p}{2}\right)^{1/8} + \frac{1}{4(p/2)^{3/8}}\right) = \mathbf{\Theta(p^{9/8})}.$$
- **Zero-Residual (`W_res = 0`) Softmax-CE Variant:** even with $W_{\text{res}} = 0$, $\Phi^{\text{FFN}}(a,b,c) = F^*(a,b,c) + \frac{1}{2}(\mathbf{1}_{c=2a} - \frac{1}{p}) + \frac{1}{2}(\mathbf{1}_{c=2b} - \frac{1}{p})$ has strict margin $\ge \frac{1}{2}$ on ALL $p^2$ pairs (`popZeroOneErr = 0`), pure degree-8 energy $8 (p-1)(p/2)^{1/8}$, and exact `2:2:1:1:1:1` balance!

### 3.4 Exact Memorizer Lower Bound & Sampling-Dependent Variational Gap

**Why `SoftmaxTransformer` memorization is sublinear in $n$ (`n^{3/8}` instead of `n`) — yet STILL loses by $\Theta(\alpha^{3/8} p^{1/4})\times$!**

In `GLUNet`, all 3 matrices have disjoint rows/columns per memorizing neuron, giving $\|\theta_{\text{mem}}^{\text{GLU}}\|_F^2 \ge 3(1-1/p)^{1/3} n = \Theta(\alpha p^2)$. In `SoftmaxTransformer`, **`E`, `W_V`, and `U` are shared** across all $n$ FFN neurons!
- **Sharp Lookup Memorizer Attainment** (`d = p, d_ff = n`, $E = s_E I_p$, $W_V = s_V I_p$, $U = s_U I_p$, $W_{\text{gate}}[i] = s_G e_{a_i}$, $W_{\text{up}}[i] = s_G e_{b_i}$, $W_{\text{down}}[:,i] = s_D \cdot \text{centeredOneHot}(y_i)$):
  Balancing $A = p s_E^2, B = p s_V^2, C = p s_U^2, G = n s_G^2, D = n(1-1/p) s_D^2$ under $A^2 B^2 C G^2 D = 16 p^5 n^3 (1-1/p)$ gives:
  $$\|\theta_{\text{lookup}}^{\text{SMT}}\|_F^2 = 8 \, p^{5/8} n^{3/8} (1 - 1/p)^{1/8} = \mathbf{8 \, \alpha^{3/8} (1 - 1/p)^{1/8} \, p^{11/8}}.$$
- **Elementary General Rank-1 Memorizer Lower Bound (directly in terms of sampling observables `c_max(S), d_max(S)`!):**
  For ANY uniform-attention, zero-residual `SoftmaxTransformer` dedicating a distinct FFN neuron `idx i` to each training pair `data i = (a_i, b_i) ↦ y_i`, bounding the target-class logit $1 - \frac{1}{p} \le \|U[y_i,:]\|_2 \|W_{\text{down}}[:,\text{idx }i]\|_2 \|W_{\text{gate}}[\text{idx }i,:]\|_2 \|W_{\text{up}}[\text{idx }i,:]\|_2 \|W_V\|_{\text{op}}^2 \frac{\|E_{a_i}\|_2^2 + \|E_{b_i}\|_2^2}{2}$, applying 5-way Hölder (`1/6 + 1/6 + 1/6 + 1/6 + 2/6 = 1`) and weighted AM-GM (`2:2:1:1:1:1`) with effective value rank $r_{\text{eff}}(W_V) := \|W_V\|_F^2 / \|W_V\|_{\text{op}}^2$ proves **with zero SVD needed in Lean**:
  $$\|\theta_{\text{mem}}\|_F^2 \;\ge\; \frac{8}{\sqrt{2}} \cdot \frac{n^{3/4} \, r_{\text{eff}}(W_V)^{1/4}}{c_{\max}(S)^{1/8} \, d_{\max}(S)^{1/4}} \, \left(1 - \frac{1}{p}\right)^{1/4}.$$
  *(Note: exact lookup interpolation of $n$ distinct examples requires $\binom{\text{rank}(W_V)+1}{2} \ge n \implies \text{rank}(W_V) \ge \sqrt{n}$, and at well-conditioned $W_V$ with $r_{\text{eff}}(W_V) = \Theta(p)$ and balanced sampling $c_{\max}(S), d_{\max}(S) = \Theta(\alpha p)$, this bound matches the sharp lookup memorizer **to the exact exponent** $\Theta(\alpha^{3/8} p^{11/8})$!)*

- **Unified Variational Separation Across All Sampling Regimes:**
  1. **Clean Balanced (`WoR`, `IID`, `BetaMixing`):**
     $$\frac{\|\theta_{\text{mem}}^{\text{SMT}}\|_F^2}{\|\theta_{\text{Fourier}}^{\text{SMT}}\|_F^2} = \Theta\!\left(\alpha_{\text{eff}}^{3/8} \, p^{1/4}\right), \qquad \text{crossover } n_{\text{cross}} = \Theta(p^{4/3}) \text{ (identical to `GLUNet`!)}.$$
  2. **Skewed (`SelectionBiased`):** inflating $c_{\max}(S), d_{\max}(S) \approx w_{\max} \alpha p$ **shrinks the variational gap by $w_{\max}^{-3/8}$**, quantitatively predicting delayed/suppressed grokking under strong Zipfian token skew!
  3. **Global Architecture-Agnostic 3D Dual-Certificate Separation (`μ₃(S) < 1`, `c_min(S) > 0`):** for **every** `SoftmaxTransformer` interpolating $F^*$ on $S$, `sparse_fourier_l1_exact_recovery` forces $\|\widehat{F_\theta}\|_1 \ge (p-1)p^2 + (1 - \mu_3(S))\|\mathcal{P}_{T_3^c}(\widehat{F_\theta})\|_1$ (note $F^{\text{res}}$ and FFN self-terms live on $\{k_1=0\}\cup\{k_2=0\} \subseteq T_3^c$ and vanish identically on $T_3$!).
  4. **Label Noise (`η_noise > 0`):** memorizing the $\eta n$ corrupted labels costs extra energy $\Theta((\eta \alpha)^{3/8} p^{11/8})$, whereas clean Fourier pays only training loss $\eta \cdot \text{margin}$ and attains the Bayes-optimal logit $\gamma_*(\eta) = \log\!\left(\frac{(1-\eta)(p-1)}{\eta}\right)$ with `popZeroOneErr = 0` inside the Goldilocks WD window $\lambda_{\text{no-mem}}(\eta, \alpha, p) < \lambda < \lambda_{\text{crit}}^{\text{SMT}}(\alpha, \eta, p)$.

---

## 4. Closing the Dynamics Seam (Predictive ODE + Lean)

### 4.1 Closing Wave 7.3's `err_sub` Seam via 3D Plancherel (Exact Zero Diagonal Self-Perturbation!)

In `SparseGLUMacroODE.lean:10-15`, the ONLY unclosed seam is that the perturbed ODE inequalities were assumed with abstract `err_sub` rather than derived from `coordGrad (gluSparseMSELoss data)`. Here is the **exact harmonic-analysis closure**, working identically for both `GLUNet` and `SoftmaxTransformer`:

1. **Exact Centered-Measure Decomposition:** For any empirical measure $\nu_S$ on $\mathbb{Z}_p^2$ (covering `WoR`, `IID`, `SelectionBiased`, `BetaMixing`) and noisy labels $Y_i$ with $\mathbb{E}[\mathbf{1}_{Y=c} - \frac{1}{p} \mid x] = (1-\eta) F^*(x,c)$:
   $$L_{\nu_S, Y}(\theta) = \alpha_{\text{scale}} L_{\text{full}, (1-\eta) F^*}(\theta) + \Delta_{\nu_S}(\theta) + \Delta_{\text{label}}(\theta) + \text{const},$$
   where $\delta_S(a,b) := \nu_S(a,b) - \frac{1}{p^2}$ satisfies $\sum_{a,b} \delta_S(a,b) = 0$ and $\max_{(q_1,q_2)\neq(0,0)} |\widehat{\delta_S}(q_1,q_2)| = \mu_2(\nu_S)$.
2. **Exact 3D Plancherel Directional Derivative (`fourier3D_plancherel`):** For any residual $R = F_\theta - (1-\eta)F^*$ and any directional logit derivative $V = D_\theta F_\theta[\xi]$:
   $$\langle \xi, \nabla_\theta \Delta_{\nu_S}(\theta) \rangle = \frac{\alpha_{\text{scale}}}{p^3} \sum_{\substack{(q_1,q_2)\neq (0,0) \\ (k_1,k_2,k_3)}} \widehat{\delta_S}(q_1, q_2)\, \widehat{R}(k_1,k_2,k_3)\, \overline{\widehat{V}(k_1+q_1, k_2+q_2, k_3)}.$$
3. **Exact Zero Diagonal Self-Perturbation Theorem:** Along the diagonal Fourier manifold ($R = R_{\text{diag}} = \sum_{k'=1}^K \delta A_{k'} \cos(k'(a+b-c))$, $V_k = \partial_{r_k} F = \frac{D A_k}{r_k} \cos(k(a+b-c))$), by bijection $u = a + b - c$ on $\mathbb{Z}_p$:
   $$\sum_{c \in \mathbb{Z}_p} R_{\text{diag}}(a,b,c)\, V_k(a,b,c) = \frac{p}{2} \delta A_k \frac{D A_k}{r_k} \quad \text{(CONSTANT in } (a,b)\text{!)}$$
   $$\Longrightarrow \qquad \langle \partial_{r_k} \theta,\; \nabla_\theta \Delta_{\nu_S}(\theta) \rangle = \mathbf{0} \quad \text{IDENTICALLY FOR EVERY } \nu_S \text{ WITH } \sum \nu_S = 1!$$
4. **Exact Closed-Form `err_sub` Bound from `coordGrad`:**
   - **Diagonal mode perturbation** arises ONLY from (a) off-diagonal energy $E$ interacting with $\delta_S$ (`≤ c₁ μ₂(ν_S) √E`), (b) finite-temperature attention perturbation `|w_j - 1/2| ≤ |β| ‖WQ‖ ‖WK‖ ‖E‖²` (`≤ c_β |β| q`), and (c) label noise projection `≤ c_η μ_noise(S, η)`.
   - **Off-diagonal energy driving** arises directly from `μ₂(ν_S)` coupling $R_{\text{diag}}$ into off-diagonal modes (`≤ B_sub μ₂(ν_S)`) PLUS mini-batch stochastic variance (`+ η_lr σ_B²`):
     $$\frac{dE}{dt} \;\le\; -2\lambda E + c_0\, \mu_2(\nu_S)\, B_{\text{diag}} + \eta_{\text{lr}}\, \sigma_B^2.$$
   - Setting **`err_sub := μ₂(ν_S) + μ_noise(S, η) + (η_lr / B_diag) σ_B²`** closes Wave 7.3's seam completely on real `coordGrad`!

### 4.2 Exact Degree-8 Invariant Ray & Full Predictive Macroscopic ODE for `SoftmaxTransformer`

A crucial algebraic miracle makes the 9-matrix `SoftmaxTransformer` reduce to a **1-D per-frequency ODE** without approximation on the uniform-attention Fourier subspace:

- Along the `2:2:1:1:1:1` balanced ray $r_E = r_V = \sqrt{2}\, r_k$, $r_G = r_{\text{up}} = r_D = r_U = r_k$ (unit-Frobenius Fourier blocks), because $\frac{\deg(E)}{\sqrt{2}} = \frac{2}{\sqrt{2}} = \sqrt{2}$, **every single matrix block has the exact same radial drift**:
  $$\frac{\dot{r}_{E,k}}{\sqrt{2}} = \frac{\dot{r}_{V,k}}{\sqrt{2}} = \dot{r}_{G,k} = \dot{r}_{\text{up},k} = \dot{r}_{D,k} = \dot{r}_{U,k} = \dot{r}_k!$$
- **Exact Coupled Macroscopic Predictive System** for `(r_k, E, q)` (with $a_{\text{SMT}} = \frac{2}{p^2}$ when `W_res` cancels self-terms, or $a_{\text{SMT}} = \frac{3}{p^2}$ and target $\frac{2}{3} M_{\text{eff}}$ when `W_res = 0`; $M_{\text{eff}} := (1 - \eta_{\text{noise}})\sqrt{p/2}$):
  $$\begin{aligned}
  \dot{r}_k &= \mathcal{P}_{\text{opt}}\!\Big(\alpha_{\text{eff}}\, a_{\text{SMT}}\, r_k^7 \big(M_{\text{eff}} - r_k^8\big) \pm c_1 \mu_2(\nu_S)\sqrt{E} \pm c_\eta \mu_{\text{noise}} \pm c_\beta |\beta| q\Big) - \lambda\, r_k, \\
  \dot{E} &\le -2\lambda\, E + \mu_2(\nu_S)\, B_{\text{sub}} + \mu_{\text{noise}}\, B_\eta + \eta_{\text{lr}}\, \sigma_B^2, \\
  \dot{q} &\le -2\lambda\, q + O(|\beta|\, q\, \text{loss}).
  \end{aligned}$$
  Here $\mathcal{P}_{\text{opt}}(g) = g$ for **Euclidean GD/SGD**, and $\mathcal{P}_{\text{opt}}(g) = \frac{g}{|g| + \varepsilon_a}$ (`adaptivePrecond`) for **AdamW**!

### 4.3 Quantitative Predictions (Directly Testable in Phase 2 & Provable in Phase 3)

| Observable | Exact Degree-$D$ Formula ($D = 8$ for `SoftmaxTransformer`, $D = 3$ for `GLUNet`) | `SoftmaxTransformer` ($D = 8$) Prediction |
|---|---|---|
| **Critical Collapse Weight Decay $\lambda_{\text{crit}}$** | $\frac{D}{2D-2}\!\left(\frac{D-2}{2D-2}\right)^{\frac{D-2}{D}} \alpha_{\text{eff}}\, a\, M_{\text{eff}}^{\frac{2D-2}{D}}$ | $\lambda_{\text{crit}}^{\text{SMT}} = \frac{8 \cdot 3^{3/4}}{7^{7/4} \cdot 2^{7/8}}\, \alpha_{\text{eff}}\, (1 - \eta_{\text{noise}})^{7/4}\, p^{-9/8} \approx 0.330\, \alpha_{\text{eff}} (1-\eta)^{7/4} p^{-9/8}$ |
| **Equilibrium Fourier Norm** | $8 (p - 1) r_{\text{eq}}^2 \approx 8 (p-1) M_{\text{eff}}^{1/4}$ | $\|\theta^*\|_F^2 \approx 8 (1-\eta)^{1/4} (p/2)^{1/8} (p - 1) = \Theta((1-\eta)^{1/4} p^{9/8})$ |
| **Plain GD Escape Time** | $\int_{r_0}^{r_{\text{mid}}} \frac{dr}{\alpha a M r^{D-1}} \approx \frac{1}{(D-2) \alpha_{\text{eff}} a M_{\text{eff}}\, r_0^{D-2}}$ | **$T_{\text{GD}} \propto \frac{p^{3/2}}{\alpha_{\text{eff}}(1-\eta)\, r_0^6}$** — extreme $\mathbf{O(1/r_0^6)}$ small-init stall! |
| **AdamW Escape Time** (`|g| ≥ κ ε_a`) | $T_{\text{AdamW}} \le \frac{M_{\text{eff}}^{1/D}}{2\gamma}$, $\gamma \le \frac{\kappa}{\kappa+1} - \lambda M_{\text{eff}}^{1/D}$ | **$T_{\text{AdamW}} = O\!\left(\frac{p^{1/16}}{\gamma}\right)$** — **$\mathbf{\Omega(1/r_0^6)}$ speedup** over plain GD! |
| **Memorizer → Fourier Grokking Time (Riemannian WD Phase)** | $T_{\text{grok}} \approx \frac{1}{2 \lambda \mu_{\text{MB}}} \log\!\left(\frac{E_{\text{mem}} - E_{\text{Fourier}}}{\Delta_{\text{margin}}}\right)$ | Scales as $\mathbf{\frac{1}{\lambda} \log\!\big(\alpha_{\text{eff}}^{3/8} p^{1/4} / w_{\max}^{3/8}\big)}$ — faster with higher $\lambda < \lambda_{\text{crit}}$, slower under skew $w_{\max}$ or IID coupon-collector drop $\alpha_{\text{eff}} < \alpha_{\text{nom}}$! |
| **Noise / Mini-Batch Generalization Condition** | $E_{\text{floor}} = \frac{\mu_2 B_{\text{sub}} + \mu_{\text{noise}} B_\eta + \eta_{\text{lr}} \sigma_B^2}{2\lambda} < E_{\text{margin}}$ | Requires $\lambda \in (\lambda_{\text{floor}}(\mu_2, \eta, \sigma_B^2),\; \lambda_{\text{crit}}(\alpha_{\text{eff}}, \eta))$ — predicts exact **Goldilocks WD window collapse** when $\eta$ or $\eta_{\text{lr}} \sigma_B^2$ is too large or $\alpha_{\text{eff}}$ too small! |

*(For **Cross-Entropy** vs MSE: near the uniform plateau $\ell \approx 0$, $\nabla_\ell \text{CE}(\ell, y) = \text{softmax}(\ell) - e_y = \frac{1}{p}(I - \frac{1}{p}\mathbf{1}\mathbf{1}^T)\ell - F^*(x) + O(\|\ell\|^2)$, so the local initial-escape ODE is **identical to MSE up to the exact factor $1/p$** in the linear restoring term, giving the same $r^7$ escape law and $O(1/r_0^6)$ AdamW speedup, while the late-stage margin grows logarithmically $\gamma(t) \sim \log(\frac{1}{\lambda})$ instead of saturating at $M_{\text{eff}}$!)*

### 4.4 Honest Assessment of `oc.ma.softmax_transformer_joint_gd`

Examining every quantifier of `smtJointGDConclusion` (`ExpandedMaster/Part2.lean:446-468`):
- **What is favorable:** we may choose `α_c < 3/4` (e.g., `α_c = 0.74`), arbitrarily small `β > 0` (making softmax attention `(1/2 ± O(β), 1/2 ∓ O(β))`), small `ropeAngles` (only one `k` nonzero), any zero-mean `ν` with `0 < Var(ν) ≤ 1/d`, and any `η, wd > 0, T_conv : ℕ`. Even at minimal narrow width `(p=5, d=10, d_ff=10)`, `d = 2p` has $> 2\times$ headroom over the minimal Fourier width `p - 1 = 4`.
- **What is genuinely hard / potentially obstructing:** `isotropicSmtInit` forces **identical single-scale `ν`** across all 9 matrices, and the optimizer is **plain constant-LR GD** (no AdamW, no 2-scale init). At small `σ`, the degree-4 residual path moves `σ⁻⁴×` faster than the degree-8 FFN path (`r^7`), risking early attraction toward rank-1 residual sub-manifolds before FFN wakes up; at larger `σ = 1/√d`, non-convex symmetry-breaking across `p` frequencies at narrow `d = 2p` is a genuine global basin-of-attraction problem.
- **Recommended two-pronged honesty strategy:**
  1. **Phase 2 Empirical Decider (30-second test):** run `ExactLeanSoftmaxTransformer` on `(p=5, d=10, d_ff=10)` and `(p=7, d=14, d_ff=14)` with `α = 0.74` (`n = 19..24` for `p=5`), `β = 1e-3`, plain GD + WD from Rademacher `σ = 1/√d` across 100 seeds.
     - If success probability is `< 1 - 1/p = 0.80` across all `(η, wd, σ ≤ 1/√d)`, we have empirical evidence of a **narrow-width plain-GD obstruction** (which could guide a quantitative refutation at `p = 5, d = 10, d_ff = 10`!).
     - If success probability is `≥ 0.95` (likely, given 6/6 on full table in `run_wave6`!), then `oc.ma.softmax_transformer_joint_gd` is **TRUE**, while its uniform-in-`p` global random-init basin proof remains genuinely open (just like narrow-width global GD convergence for all deep non-convex nets).
  2. **Phase 3 Lean Scope:** keep `oc.ma.softmax_transformer_joint_gd` **honestly open** (zero fake claims!), while proving the complete **narrow-width (`d ≥ 2p, d_ff ≥ 2p`) variational + Riemannian + real-`coordGrad` local-basin macroscopic ODE theory across all 5 sampling regimes**, strictly advancing the `ModArith` Pareto frontier!

---

## 5. Recommended Lean File Architecture for Phase 3

Minimal, zero side-quests, every file `≤ 700L`, strict 4-category DAG (`MathlibExt → ProblemSpace → Theorems → Export`), **zero edits to `tools/atlas_engine/`**, and **zero duplicate definitions** (100% grounded on `ProblemSpace.Assumptions.World.{Sampling,Task}` and `Theorems.Tasks.ModArith.SOTAArchs`).

### Layer 1 (`formal/core/MathlibExt/`) — Only 2 Small General Extensions

1. `MathlibExt/Geometry/SubmanifoldWD.lean` *(or new `MathlibExt/Geometry/WeightedHomogWD.lean`, ~250L, to keep `SubmanifoldWD.lean` ≤ 700L since it is already 619L!)*
   - `weightedHomog_kkt_balance`: for any weighted-homogeneous map $\Phi = \Phi_1 + \Phi_2$ with block Euler degrees $w_r \in \mathbb{N}$, every Riemannian KKT point satisfies $\|x_r\|^2 = w_r \langle \Lambda, \Phi_1 \rangle + \dots$ and exact total Euler identity.
2. `MathlibExt/ODE/DegreeDMacroFlow.lean` *(~450L, pure Layer-1 generalization of `PerturbedMacroFlow` from `D = 3` to arbitrary `D ≥ 3`)*
   - `degreeDSaddleNodeCrit D α a M`, `degreeD_saddle_node_collapse` (continuous + discrete Euler), `coupled_sparse_degreeD_trapping_and_convergence`, `nonlinear_adaptive_escape_vs_euclidean_degreeD` (exact `Ω(1 / r₀^{D-2})` speedup, instantiating `D = 8` for `SoftmaxTransformer` and recovering `D = 3` for `GLUNet`!).
3. `MathlibExt/Harmonics/AbelianDualCertificate/Coherence2D.lean` *(~350L, extends `AbelianDualCertificate`)*
   - `offDiagCoherence2D D ν` (`μ₂(ν)`), exact 3D-Plancherel perturbation bound `plancherel_weighted_residual_bound`, and **exact zero diagonal self-perturbation identity** `sum_diag_cos_orthog_const_in_ab` + probabilistic concentration of `μ₂` for WoR / IID / SelectionBiased / BetaMixing via `bernoulliProduct_weightedSum_tail` and hypergeometric / Hoeffding tails.

### Layer 3 (`formal/core/Theorems/Tasks/ModArith/`) — 3 Clean Modular Families

4. `Theorems/Tasks/ModArith/SmtRiemannianVariationalLaw/` *(~4 parts × ≤ 550L + ~200L umbrella `SmtRiemannianVariationalLaw.lean`)*
   - `Part1.lean`: **6th exact balance symmetry** `SmtBalExt.ffnDown` (`‖W_gate[j]‖² = ‖W_up[j]‖² = ‖W_down[:,j]‖²`), complete `‖θ‖² = 4q + 8g + 4r` energy law, and narrow balanced Fourier `SoftmaxTransformer` (`narrowFourierSMT p π`, active width `p - 1` embedded in `d ≥ 2p, d_ff ≥ 2p`) with exact `centeredOneHot` logits, `popZeroOneErr = 0`, and closed-form energy `(p-1)(8(p/2)^{1/8} + (1/4)(p/2)^{-3/8})`.
   - `Part2.lean`: Exact `SoftmaxTransformer` rank-1 memorizer lower bound `smt_rank1_memorizing_sqSum_lower_bound` (`≥ (8/√2) n^{3/4} r_eff(W_V)^{1/4} / (c_max^{1/8} d_max^{1/4}) (1-1/p)^{1/4}`), sharp lookup attainment (`8 p^{5/8} n^{3/8} (1-1/p)^{1/8}`), and `Θ(α^{3/8} p^{1/4})×` variational gap + skew (`w_max^{-3/8}`) & label-noise (`η`) comparisons.
   - `Part3.lean`: Riemannian zero-loss submanifold `smtConstraintMap`, `smtConstraintFDeriv`, universal sparse membership of `narrowFourierSMT`, automatic 6-way KKT balance + Euler energy law `4q + 8⟪Λ, Φ^FFN⟫ + 4⟪Λ, Φ^res⟫`, and exact full-table KKT criticality with 2-component multiplier `Λ_* = λ₁ F* - λ₂ F^self`.
   - `SmtRiemannianVariationalLaw.lean`: Canonical `TheoremFamily` on `relabelRegion`, Tier-A `WellPosedWitnessed`, and `StrictlyDominates` over `exactRegion` (and over the old unbalanced `fourierSoftmaxTransformer` norm!).

5. `Theorems/Tasks/ModArith/SmtUnifiedSamplingBridge/` *(~2 parts × ≤ 550L + ~200L umbrella `SmtUnifiedSamplingBridge.lean`)*
   - `Part1.lean`: Unified `SamplingSufficientStats` record `(α_eff, μ₂, μ₃, c_min, c_max, d_max, δ_bal, η_noise, σ_B²)` + exact reduction theorems from ALL 5 canonical `ProblemSpace` predicates (`GuardedWithoutReplacement`, `IID`, `GuardedSelectionBiased`, `GuardedSymmetricLabelNoise` / `GuardedContaminated`, `BetaMixing` / `Bootstrap`).
   - `Part2.lean`: Exact 3D dual-certificate recovery (`μ₃ < 1, c_min > 0`) + constant-logit trap elimination (`δ_bal`) + `SymmetricLabelNoise` `(1-η)` target-shrinkage identity for `SoftmaxTransformer` across all 5 regimes.
   - `SmtUnifiedSamplingBridge.lean`: Unified `TheoremFamily`s with kernel-checked `Dominates` / `StrictlyDominates` chain (`SelectionBiased(c=1) ⪰ IID`, `BetaMixing(β=0,τ=1) ⪰ IID`, `GuardedSymmetricLabelNoise(η=0) ⪰ Clean`, `DualCert(μ₃<1) ≻ MajorityFiber`).

6. `Theorems/Tasks/ModArith/SmtSparseMacroDynamics/` *(~3 parts × ≤ 600L + ~250L umbrella `SmtSparseMacroDynamics.lean`)*
   - `Part1.lean`: **Exact `2:2:1:1:1:1` Fourier Macro-Coordinates & Exact Full-Table `coordGrad` Derivation** (`smtMacroCoords`, `coordGrad_ridge_smtFullMSE_macro` proving exact invariance of the `r_E = r_V = √2 r` ray and exact degree-8 ODE `r' = (2α/p²) r⁷(M_eff - r⁸) - wd r`, plus `W_res = 0` variant).
   - `Part2.lean`: **Closing the `err_sub` Seam on Real `coordGrad`!** Proves `smtSparseMSELoss_decomp` + **zero diagonal self-perturbation** + explicit deterministic bounds on `coordGrad (smtSubsamplePerturb)` in terms of `μ₂(ν_S)`, `η_noise`, finite-temperature `|β| q`, and mini-batch variance `σ_B²`.
   - `Part3.lean`: Instantiates `DegreeDMacroFlow` (`D = 8`) directly on the real `coordGrad`-derived differential inequalities:
     1. Super-critical saddle-node collapse no-go (`wd > λ_crit^(8)(α_eff, η_noise, p)`),
     2. Coupled `(r, E, q)` local-basin persistent `popZeroOneErr = 0` across all 5 sampling regimes,
     3. True nonlinear AdamW (`|g| ≥ κ ε_a`) vs. Euclidean GD **`Ω(1/r₀⁶)` escape separation**!
   - `SmtSparseMacroDynamics.lean`: Canonical `BatchSetup` `TheoremFamily`s (`d ≥ 2p, d_ff ≥ 2p`), Tier-A `WellPosedWitnessed`, and `StrictlyDominates` over `exactRegion` and `GLUNet` `D = 3` scaling!

### Layer 4 (`formal/core/Export/Tasks/`) — Auto-Discovered, Zero Engine Edits

7. `Export/Tasks/ModArithSmtUnifiedSampling.lean` *(~150L)*: registers all new `TheoremFamily`s, `StrictlyDominates` edges, and witnesses; automatically discovered by `lake exe certify_atlas` with **zero edits to `tools/atlas_engine/`**.
