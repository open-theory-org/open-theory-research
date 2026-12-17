# Phase 2 Calibration Report: First-Principles Pre-Training Predictor for Small Transformers on Modular Addition

**Frozen Predictor Module:** [`smt_predictor.py`](file:///Users/matthieu/.gemini/antigravity-cli/brain/52488eda-d871-4759-b6cd-a1c53d4faa29/scratch/smt_phase2/smt_predictor.py)  
**Calibration Corpus (Phase 1 ONLY, strict blind isolation):** `canonical_smt_results.json` (766 runs), `standard_tf_results.json` (184 runs), `mechanism_anatomy.json` (Probes 1–4).  
**Model Class:** 100% first-principles physics equations — **zero** black-box ML regressors, **zero** lookup tables by `p`, **23 calibrated dimensionless $O(1)$ physical constants** (+ 8 structural exponents fixed directly from Phase 1 Mechanism Probes 1C / 2.1 / 2.2).

---

## 1. Exact Physical Equations

### 1.1 Sampling Sufficient Statistics & Swap-Symmetry Quotient (`compute_sampling_stats`)

Given either an explicit `(p, p)` mask $M$ (binary or multiplicity-weighted, or `train_idx` / `train_pairs`) or analytical sampling parameters `(regime, n_or_alpha, skew_gamma, skew_beta, drop_rows, drop_diags, drop_tokens, mask_type, eta_noise, batch_size)`:

1. **Unique & Symmetrized Coverage:**
   $$\alpha_{\mathrm{uniq}} = \frac{|\mathrm{supp}(M)|}{p^2} \quad \Big(\text{IID analytical: } 1 - (1 - p^{-2})^{n}\Big), \qquad \alpha_{\mathrm{sym}} = \frac{|\mathrm{supp}(M + M^\top)|}{p^2}.$$
2. **Architecture Swap-Symmetry Factor $\tau_{\mathrm{sym}} \in [0, 1]$:**
   $$\tau_{\mathrm{sym}} = \begin{cases} \dfrac{1}{1 + c_\beta \beta}, & \text{canonical RoPE SMT}, \\[6pt] 1.0 \text{ (}H=1\text{) or } 0.85 \text{ (}H>1\text{)}, & \text{StdTF, } \texttt{pos=none}, \texttt{3tok}, \\ 0.60, & \text{StdTF, } H=1 \text{ or } (\texttt{QuadGLU} + \texttt{LN/RMS}), \\ 0.05, & \text{StdTF, } \texttt{learned/RoPE} + H \ge 2. \end{cases}$$
3. **Effective Coverage & Effective 2D/3D Fourier Coherence:**
   $$\alpha_{\mathrm{eff}} = \tau_{\mathrm{sym}}\,\alpha_{\mathrm{sym}} + (1 - \tau_{\mathrm{sym}})\,\alpha_{\mathrm{uniq}},$$
   $$\mu_{2D}(M) = \max_{(q_1,q_2)\neq(0,0)} \frac{|\widehat{M}[q_1, q_2]|}{\sum M}, \qquad \mu_{2D,\mathrm{eff}} = \tau_{\mathrm{sym}}\,\mu_{2D}(M_{\mathrm{sym}}) + (1 - \tau_{\mathrm{sym}})\,\mu_{2D}(M).$$
   - Exact $O(p^2 \log p)$ identity for Lean's 3D `AbelianDualCertificate.offDiagBias3D`: defining $W[a,b] = \mathbf{1}_{S}(a,b)/c_{(a+b)\bmod p}$,
     $$\mu_{3D}(S) = \max_{(q_1,q_2)\neq (0,0)} \frac{|\widehat{W}[q_1,q_2]|}{\sum W}$$
     (verified against brute-force 3D DFT to $< 10^{-16}$).
   - Joint (non-marginal) coherence $\mu_{2D,\mathrm{joint}}$ restricts to $q_1 \neq 0 \land q_2 \neq 0$, separating pure-row missingness (which transfers via shared token embeddings $E$) from true $(a,b)$ cross-correlation traps (`diffband`, `quadrant`).
   - This single $\tau_{\mathrm{sym}}$ law unifies the two Phase 1 bombshells: `diff_arc` on Canonical SMT ($\tau_{\mathrm{sym}}\approx 0.91 \implies \alpha_{\mathrm{eff}}\approx 0.96, \mu_{2D,\mathrm{eff}}\approx 0.06 \implies$ groks `1.000`) vs. `diffband` on Standard Causal TF ($\tau_{\mathrm{sym}}=0.05 \implies \alpha_{\mathrm{eff}}\approx 0.50, \mu_{2D,\mathrm{eff}}\approx 0.64 \implies$ fails `0.000`).
4. **Hard Structural Ceilings (Population & Held-Out Test Set):**
   - $k_{\mathrm{cls}} = |\{s \in \mathbb{Z}_p : c_s = 0\}|$, $k_{\mathrm{tok}} = |\{t \in \mathbb{Z}_p : \sum_b M_{t,b} + \sum_a M_{a,t} = 0\}|$ (tokens unseen in **both** slots $a$ and $b$).
   - Population ceilings: $\mathrm{ceil}_{\mathrm{tok}} = (1 - k_{\mathrm{tok}}/p)^2$, $\mathrm{ceil}_{\mathrm{cls}} = 1 - k_{\mathrm{cls}}/p$, $\mathrm{hard\_ceiling} = \min(\mathrm{ceil}_{\mathrm{tok}}, \mathrm{ceil}_{\mathrm{cls}})$.
   - Exact held-out test ceiling (all missing-token and missing-class pairs land in the test set):
     $$\mathrm{test\_ceiling} = \min\!\left(\max\!\left(0, \frac{\mathrm{ceil}_{\mathrm{tok}} p^2 - n_{\mathrm{uniq}}}{p^2 - n_{\mathrm{uniq}}}\right),\; \max\!\left(0, \frac{\mathrm{ceil}_{\mathrm{cls}} p^2 - n_{\mathrm{uniq}}}{p^2 - n_{\mathrm{uniq}}}\right)\right)$$
     (computed directly over unseen pairs when explicit $M$ is given).

---

### 1.2 Mini-Batch Effective Weight Decay & Two-Stage Collapse Boundaries

1. **Mini-Batch Effective Weight Decay ($v_B = \max(0, 1/B - 1/n_{\mathrm{total}})$):**
   $$wd_{\mathrm{eff}} = \begin{cases} wd \cdot \sqrt{1 + c_B \, v_B}, & \text{AdamW (variance attenuation in }\sqrt{v_t}\text{)}, \\ wd, & \text{GD+WD / SGD+WD / Adam+L2}. \end{cases}$$
   In mini-batch GD+WD, stochastic variance diverges late in training when $\mathrm{lr}_{\mathrm{eff}} / B > \theta_{\mathrm{div,GD}} = 0.015$.
2. **Two-Stage Saddle-Node Collapse Boundaries (`lr`-invariant):**
   - **Canonical SMT (`GD+WD` / `Adam+L2`):**
     $$wd_{\mathrm{crit}}^{\mathrm{FFN}}(p, \alpha_{\mathrm{uniq}}, \eta) = 0.332 \, p^{-1.382} \left(\frac{\alpha_{\mathrm{uniq}}}{0.5}\right)^{-\gamma_\alpha^{\mathrm{wd}}} (1 - \eta)^{7/4}, \qquad wd_{\mathrm{crit}}^{\mathrm{zero}} = 2.0 \, wd_{\mathrm{crit}}^{\mathrm{FFN}}.$$
     Under plain GD+WD from small initialization $\sigma < \sigma_{\mathrm{ref}} = d^{-1/2}$, the degree-8 dynamic escape barrier reduces the effective cliff to $wd_{\mathrm{crit}}^{\mathrm{dyn}} = wd_{\mathrm{crit}}^{\mathrm{FFN}} (\sigma/\sigma_{\mathrm{ref}})^{\gamma_{\mathrm{init}}}$; at large initialization $\sigma > \sigma_{\mathrm{ref}}$, degree-6 Lipschitz blow-up diverges when $\mathrm{lr} \cdot (\sigma/\sigma_{\mathrm{ref}})^4 > 0.72$.
   - **Standard TF (`AdamW`):**
     $$wd_{\mathrm{crit}}^{\mathrm{zero}} = wd_{\mathrm{crit}}^{\mathrm{std}} \cdot f_{\mathrm{norm,crit}} \cdot f_{\mathrm{ffn,crit}} \cdot f_{\mathrm{cap,crit}} \cdot (1 - \eta)^{7/4}, \qquad wd_{\mathrm{crit}}^{\mathrm{FFN}} = 0.65\, wd_{\mathrm{crit}}^{\mathrm{zero}},$$
     with $f_{\mathrm{norm,crit}} \approx 0.606$ for `LN`/`RMS`, $f_{\mathrm{ffn,crit}} = 1.45$ for `QuadGLU`/`SwiGLU`, and coupled-L2 `SGD (m=0.9)` / plain `GD` collapsing at $0.0020$ / $0.0055$.

---

### 1.3 Critical Coverage $\alpha_{\mathrm{crit}}$, Timescales $(T_{\mathrm{mem}}, T_{\mathrm{grok}})$, Slingshot & Minimum Norm

1. **Critical Coverage $\alpha_{\mathrm{crit}}$ & Margin $\Delta\alpha = \alpha_{\mathrm{eff}} - \alpha_{\mathrm{crit}}$:**
   - **Canonical SMT** (in $\alpha_{\mathrm{eff}}$ space):
     $$\alpha_{\mathrm{crit}}^{\mathrm{SMT}} = c_0^{\mathrm{smt}} p^{-\gamma_p^{\mathrm{smt}}} - 0.055\log_2\!\left(\frac{d}{2p}\right) + \delta_{\mathrm{act}} + \delta_{W_{\mathrm{res}}} + c_{\mathrm{imb}}(0.65 - c_{\min,\mathrm{act}}) + c_{\mathrm{coh}}^{\mathrm{smt}}(\mu_{2D,\mathrm{eff}} - \mu_{\mathrm{rand}} - 0.85\tfrac{k_{\mathrm{cls}}}{p})_+ + c_\eta^{\mathrm{smt}}\eta.$$
   - **Standard TF** (sparse-Fourier width capacity $d_{\min}(p) = 44 + K_{\mathrm{eff}}(p)$, where $K_{\mathrm{eff}}(p) = 1.093\,p^{0.435}$):
     $$\alpha_{\mathrm{crit}}^{\mathrm{Std}} = c_0^{\mathrm{std}} p^{-0.478} + 0.35\left(\frac{d_{\min}(p)}{d} - 1\right)_+ + \delta_{\mathrm{pos}} + \delta_{\mathrm{ffn}} + c_{\mathrm{imb}}(0.65 - c_{\min,\mathrm{act}}) + c_{\mathrm{coh}}^{\mathrm{std}}(\mu_{2D,\mathrm{joint,eff}} - \mu_{\mathrm{rand}} - 0.85\tfrac{k_{\mathrm{cls}}}{p})_+ + 0.25\eta,$$
     with dominant CE noisy-memorization clean-accuracy damping $\exp(-c_\eta^{\mathrm{std}}\,\eta)$.
2. **Memorization & Grokking Timescales:**
   $$T_{\mathrm{mem}} = \begin{cases} \frac{0.45}{\mathrm{lr}} \, f_{\mathrm{norm}} \, (1 + 350 c_{\mathrm{fam}} v_B), & \text{AdamW / Adam+L2}, \\ \frac{8 p}{\mathrm{lr}_{\mathrm{eff}}} \, f_{\mathrm{init}}(\sigma/\sigma_{\mathrm{ref}}), & \text{GD+WD / SGD+WD}, \end{cases}$$
   $$T_{\mathrm{grok}} = T_{\mathrm{mem}} + \frac{C_{\mathrm{clock}}(\text{arch, norm, seq, ffn})}{\mathrm{lr}_{\mathrm{eff}} \cdot wd_{\mathrm{eff}}^{0.85} \cdot \max(0.025, \Delta\alpha)^{0.60}},$$
   with `LN`/`RMS` accelerating the grokking clock by $1/f_{\mathrm{norm,clock}} \approx 5.5\times$ and 2-token causal sequences by $\approx 3.3\times$. Finite-budget progress $u = (T_{\max} - T_{\mathrm{mem}})_+ / (T_{\mathrm{grok}} - T_{\mathrm{mem}})$ governs whether grokking completes within `max_steps`.
3. **Slingshot Instability Law:**
   - Controlled by **nominal** decoupled contraction $\mathrm{lr} \cdot wd$ (not $wd_{\mathrm{eff}}$, explaining why mini-batch AdamW improves generalization while *reducing* late-step slingshot jitter!):
     - `LN`/`RMS` Standard TF: critical threshold $\mathrm{lr} \cdot wd \cdot (1.75 \text{ if }\neg\texttt{decay\_norm}) > \theta_{\mathrm{sling,norm}} = 0.0050$.
     - Bilinear Canonical SMT: degree-6 contraction $(1 - \mathrm{lr}\cdot wd)^6$ produces baseline jitter $c_{\mathrm{drop,smt}}\sqrt{\mathrm{lr}\cdot wd}$ damped on wide-margin grokked solutions plus a severe slingshot crash above $\mathrm{lr}\cdot wd > 0.025$.
4. **Zero-Free-Parameter Riemannian Minimum Norm (Probe 1C):**
   $$\Phi_{\mathrm{ana}}(p, K_{\mathrm{eff}}, \varepsilon) = 8(4\sqrt{2})^{1/4}\, K_{\mathrm{eff}}^{3/4} \left(\log\frac{p-1}{\varepsilon}\right)^{1/4} p^{3/8}, \qquad K_{\mathrm{eff}}(p) = 1.093\,p^{0.435},$$
   with finite-`wd` GD+WD equilibrium loss $\varepsilon_{\mathrm{eq}} \approx 4.2\,wd$ blended smoothly into the degree-4 residual trap ($\|\theta\|^2 \approx 24$) and zero collapse across $wd_{\mathrm{crit}}^{\mathrm{FFN}}$ and $wd_{\mathrm{crit}}^{\mathrm{zero}}$.

---

## 2. Complete Table of Physical Constants

### 2.1 Structural Exponents Fixed Directly from Phase 1 Mechanism Probes (8 Constants, Not Re-Fit)

| Constant | Value | Source & Physical Meaning |
|---|---:|---|
| `c_ffn_gd` | `0.332` | Probe 2.1 (`R² = 0.9893`): SMT GD+WD static FFN bifurcation prefactor |
| `gamma_p_wd` | `1.382` | Probe 2.1: SMT GD+WD static FFN bifurcation prime exponent ($p^{-1.382}$) |
| `kappa_zero_ffn` | `2.000` | Probe 2.1: Two-stage cliff ratio $wd_{\mathrm{crit}}^{\mathrm{zero}} / wd_{\mathrm{crit}}^{\mathrm{FFN}}$ |
| `k_eff_scale` | `1.093` | Probe 1C (`R² = 0.9883`): Riemannian sparse Fourier frequency count prefactor |
| `k_eff_exp` | `0.435` | Probe 1C: Riemannian $K_{\mathrm{eff}}(p) = 1.093\,p^{0.435}$ |
| `gamma_p_std` | `0.478` | Probe 2.2 (`R² = 0.9912`): Standard TF $\alpha_{\mathrm{crit}}(p) \propto p^{-0.478}$ |
| `nu_div` | `0.600` | Probe 2.2: Critical slowing-down exponent $T_{\mathrm{grok}} \propto (\Delta\alpha)^{-\nu}$ |
| `gamma_wd_clock` | `0.850` | Probe 2.1 (`R² = 0.884`): Universal Riemannian WD clock exponent $T_{\mathrm{grok}} \propto wd_{\mathrm{eff}}^{-0.85}$ |

### 2.2 Calibrated Dimensionless $O(1)$ Physical Constants (23 Constants)

| Module | Constant | Value | Physical Meaning |
|---|---|---:|---|
| **A. Sampling & Symmetry** | `c_beta` | `0.1000` | RoPE inverse-temperature swap-symmetry decay $\tau_{\mathrm{sym}} = (1 + c_\beta \beta)^{-1}$ |
| | `c_imb` | `0.1180` | Active sum-class imbalance penalty on $\alpha_{\mathrm{crit}}$ |
| | `c_coh_smt` | `0.9875` | Effective 2D coherence $\mu_{2D,\mathrm{eff}}$ penalty on $\alpha_{\mathrm{crit}}$ (SMT) |
| | `c_coh_std` | `0.9330` | Effective joint 2D coherence penalty on $\alpha_{\mathrm{crit}}$ (StdTF) |
| | `c_eta_smt` | `1.1953` | Symmetric label-noise $\alpha_{\mathrm{crit}}$ shift (SMT) |
| | `c_eta_std` | `8.1200` | CE noisy-memorization clean-accuracy decay $\exp(-c_\eta^{\mathrm{std}}\eta)$ (StdTF) |
| **B. Mini-Batch WD** | `c_B_std` | `606.7961` | AdamW mini-batch gradient SNR attenuation $wd_{\mathrm{eff}} = wd\sqrt{1 + c_B v_B}$ (StdTF) |
| | `c_B_smt` | `30.0000` | AdamW mini-batch gradient SNR attenuation $c_B$ (SMT) |
| **C. Collapse Cliffs** | `gamma_a_wd` | `1.4621` | SMT GD+WD mean-CE sampling-fluctuation $\alpha_{\mathrm{uniq}}$ exponent |
| | `wd_crit_std` | `14.0000` | StdTF AdamW (`norm=none, ReLU`) `lr`-invariant collapse threshold |
| | `f_norm_crit` | `0.6057` | `LN`/`RMS` downward shift of $wd_{\mathrm{crit}}$ |
| | `gamma_init_esc` | `2.2000` | Small-init degree-8 dynamic escape cliff exponent $(\sigma/\sigma_{\mathrm{ref}})^\gamma$ |
| **D. Critical Coverage** | `c_0_std` | `2.1200` | StdTF $\alpha_{\mathrm{crit}}$ prefactor ($c_0^{\mathrm{std}} p^{-0.478}$) |
| | `c_0_smt` | `1.9200` | SMT $\alpha_{\mathrm{crit}}$ prefactor in $\alpha_{\mathrm{eff}}$ space |
| | `gamma_p_smt` | `0.3629` | SMT $\alpha_{\mathrm{crit}}$ prime exponent ($p^{-\gamma_p^{\mathrm{smt}}}$) |
| | `k_acc_smt` | `7.5677` | SMT bilinear gradual generalization sigmoid slope |
| | `k_acc_std` | `53.5371` | StdTF ReLU sharp phase-transition sigmoid slope |
| | `c_lr_eos` | `0.0541` | SMT AdamW edge-of-stability `lr` generalization shift |
| **E. Clocks & Slingshot** | `C_clock_std` | `3.1614` | StdTF AdamW normalized Riemannian WD clock constant |
| | `f_norm_clock` | `0.1819` | `LN`/`RMS` grokking clock speedup factor ($\approx 5.5\times$) |
| | `C_clock_smt` | `3.7309` | SMT AdamW normalized clock constant |
| | `theta_sling_norm` | `0.0050` | `LN`/`RMS` slingshot critical $\mathrm{lr}\cdot wd$ threshold |
| | `c_drop_smt` | `1.4385` | Bilinear SMT AdamW step-contraction jitter coefficient |

---

## 3. Full In-Sample Calibration Results (950 Runs + Mechanism Probes)

All predictions below were generated strictly from target-stripped input specifications via `smt_predictor.predict_run()` (total runtime for all 950 runs: **0.018 s**). Unified 4-class phase convention: `collapse` (`diverged` or `train < 0.50`, or `train < 0.90 & final_test < 0.30`), `grok` (`final_test >= 0.95`), `partial` (`0.30 <= final_test < 0.95` or `best_test >= 0.90`), `memorize` (`train >= 0.90 & final_test < 0.30`).

### 3.1 Summary by Architecture Family

| Family | Runs | `best_te` MAE / RMSE | `best_te` $\rho$ / $R^2$ | `final_te` MAE / RMSE | `final_te` $\rho$ / $R^2$ | 4-Class Phase Acc | Grok Bin Acc (`≥0.95`) | Grok ROC-AUC (`best` / `fin`) | $T_{\mathrm{grok}}$ $\log_{10}$-MAE (`med`, $n$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Canonical SMT** | 766 | `0.0793` / `0.1092` | `0.9171` / `0.8543` | `0.0879` / `0.1215` | `0.8909` / `0.8080` | **89.16%** | **92.17%** | **0.9427** / **0.9446** | `0.3474` (`0.2627`, 72) |
| **Standard TF** | 184 | `0.1111` / `0.1809` | `0.8599` / `0.7818` | `0.1211` / `0.1884` | `0.8499` / `0.7519` | **79.89%** | **84.24%** | **0.8825** / **0.8878** | **0.2566** (`0.2264`, 37) |
| **All Combined** | **950** | **`0.0855` / `0.1263`** | **`0.9058` / `0.8341`** | **`0.0943` / `0.1370`** | **`0.8816` / `0.7911`** | **87.37%** | **90.63%** | **0.9238** / **0.9182** | **`0.3166`** (`0.2575`, 109) |

### 3.2 Breakdown Across All 5 Sampling Regimes (+ R6 Architecture Ablations)

#### Canonical SMT (`n = 766`)
| Regime | Runs | `best_te` MAE | `final_te` MAE | Spearman $\rho$ | $R^2$ (`best_te`) | 4-Class Phase Acc | Grok ROC-AUC | $T_{\mathrm{grok}}$ $\log_{10}$-MAE ($n$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1: WithoutReplacement (AdamW + GD+WD) | 327 | `0.0765` | `0.0849` | `+0.942` | `+0.887` | `89.6%` | `0.932` | `0.403` (23) |
| R2: IID With Replacement | 78 | `0.0581` | `0.0715` | `+0.949` | `+0.910` | `89.7%` | `0.938` | `0.350` (10) |
| R3: Skewed / Structured / Coherence | 104 | `0.0893` | `0.1078` | `+0.827` | `+0.631` | `87.5%` | `0.936` | `0.343` (11) |
| R4: Label Noise | 77 | `0.0785` | `0.0819` | `+0.899` | `+0.779` | `85.7%` | `0.953` | `0.481` (2) |
| R5: Mini-Batch vs Full-Batch | 48 | `0.1114` | `0.1310` | `+0.792` | `+0.262` | `93.8%` | `0.884` | `0.254` (6) |
| R6: Architecture Ablations (WoR) | 132 | `0.0797` | `0.0773` | `+0.819` | `+0.512` | `89.4%` | `0.965` | `0.299` (20) |

#### Standard 1-Layer Transformers (`StdCausalTF` + `Std2TokTF`, `n = 184`)
| Regime | Runs | `best_te` MAE | `final_te` MAE | Spearman $\rho$ | $R^2$ (`best_te`) | 4-Class Phase Acc | Grok ROC-AUC | $T_{\mathrm{grok}}$ $\log_{10}$-MAE ($n$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1: WithoutReplacement (AdamW + SGD) | 76 | `0.1125` | `0.1149` | `+0.849` | `+0.753` | `78.9%` | `0.922` | `0.282` (13) |
| R2: IID With Replacement | 8 | `0.0552` | `0.0641` | `+0.970` | `+0.957` | `87.5%` | `1.000` | `0.317` (3) |
| R3: Skewed / Structured / Coherence | 16 | `0.1635` | `0.1675` | `+0.770` | `+0.516` | `68.8%` | `0.949` | `0.259` (3) |
| R4: Label Noise | 15 | `0.0829` | `0.0900` | `+0.888` | `+0.872` | `80.0%` | N/A (0 pos) | N/A |
| R5: Mini-Batch vs Full-Batch | 12 | `0.1602` | `0.1612` | `+0.671` | `+0.466` | `75.0%` | `0.727` | `0.083` (1) |
| R6: Architecture Ablations (WoR) | 57 | `0.0995` | `0.1241` | `+0.719` | `+0.783` | `84.2%` | `0.742` | `0.237` (17) |

### 3.3 Quantitative Physics Benchmarks (`wd_crit`, $\|\theta^*\|^2$, & Slingshot Detection)

| Physical Benchmark | Dataset / Probe | Metric | Result |
|---|---|---|---:|
| **Two-Stage FFN Cliff $wd_{\mathrm{crit}}^{\mathrm{FFN}}$** | Probe 2.1 (`p ∈ {11,17,23,31}, α ∈ {0.50,0.65}, lr ∈ {0.15,0.30}`, 6 pts) | Mean relative error | **6.18%** |
| **Two-Stage Zero Cliff $wd_{\mathrm{crit}}^{\mathrm{zero}}$** | Probe 2.1 (same 6 pts) | Mean relative error | **12.88%** |
| **Riemannian Min-Norm $\|\theta^*\|^2$ ($\Phi_{\mathrm{ana}}$, 0 free params)** | Probe 1C (`p ∈ {7,11,13,17,23,31}, ε=0.01`, 8 pts) | Mean relative error | **9.14%** |
| **Finite-`wd` GD+WD Norm $\|\theta^*\|^2$** | `R1_wor_gd` (`wd > 0`, non-collapsed, `n = 38`) | Median / Mean rel error | **6.94%** / `20.28%` |
| **Normalization Slingshot Detection** | `StdCausalTF` `arch_norm` (`drop ≥ 0.15`, `9/24` positive) | ROC-AUC / Accuracy | **0.8333** / **79.17%** |

---

## 4. Known Physical Limitations & Irreducible Variance

1. **Single-Seed Phase-Boundary Variance (`StdCausalTF`):** Near the sharp critical cliff $\alpha \approx \alpha_{\mathrm{crit}}(p)$, identical hyperparameters can differ by nearly $1.0$ across seeds (e.g., `r1_p23_a50` seed 42 groks to `1.000` while seed 137 stays at `0.038`; `r3_skew_beta1.5` gets `0.211` while `beta=3.0` gets `0.860`), setting an irreducible single-seed MAE floor around `~0.06–0.08` on `StdCausalTF`.
2. **Phase Labeling Convention Note:** Phase 1 `canonical_smt_results.json` originally used an unusually strict `partial` threshold (`best_test_acc >= 0.90`, labeling `0.30–0.89` test accuracy as `memorize`), whereas `standard_tf_results.json` used the standard threshold (`final_test_acc >= 0.30` for `partial`). Our predictor outputs the unified standard 4-class convention consistently across both families, alongside continuous `predicted_best_test_acc`, `predicted_final_test_acc`, and `p_grok` so any threshold can be audited directly.
3. **Bilinear SMT Late-Step Jitter on `final_test_acc`:** Decoupled AdamW on degree-6 bilinear SMT induces `~0.05–0.12` stochastic seed jitter between `best_test_acc` and `final_test_acc`, making exact `final_test_acc >= 0.95` classification inherently noisier than `best_test_acc >= 0.95` (`p_grok` ROC-AUC = `0.943`).

---

## 5. Freeze Verification & Usage

`smt_predictor.py` is **frozen** and verified for out-of-sample blind evaluation:
- **Python API:** `from smt_predictor import compute_sampling_stats, predict_run, recommend_recipe`
- **CLI:** `/Users/matthieu/soul/soul-model/.venv/bin/python smt_predictor.py <specs.json> -o <predictions.json>`
- Verified strict JSON output (zero `NaN`/`Inf`), zero dependencies outside `numpy` + stdlib, deterministic execution (`< 20 ms` per 1,000 specs).
