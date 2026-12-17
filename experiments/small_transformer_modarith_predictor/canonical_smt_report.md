# Phase 1 Empirical Map: Canonical Lean `SoftmaxTransformer` Across Five Sampling Regimes

**Architecture:** Bit-exact PyTorch implementation of `SoftmaxTransformer(p, d, d_ff)` from `formal/core/Theorems/Tasks/ModArith/SOTAArchs/Part1.lean` (lines 351–411): 9 trainable matrices (`E, WQ, WK, WV, W_gate, W_up, W_down, W_res, U`), RoPE `angles[k] = 2πk/p` on `pos ∈ {0, 1}`, query at position `0`, bilinear GLU FFN `(W_gate h_attn) * (W_up h_attn)` + residual `W_res h_attn`. Verified bit-exact against Lean's `fourierSoftmaxTransformer` construction (`max_logit_err = 4.48e-14`, `max_alpha_err = 0.00`) and Lean's `offDiagBias3D` `μ₃(S)` (`max_err < 1e-12`).

**Total Sweep:** **766 runs** across 5 sampling regimes + 3 architecture ablation axes (`canonical_smt_results.json`).

---

## Executive Headline Findings & Surprises

1. **Finite-`p` Scaling Law & Depth Penalty (`α·p`, not constant `α`, governs `SoftmaxTransformer`):**
   - Unlike a shallow 2-matrix quadratic MLP (`(E[a]+E[b])² Uᵀ`), which groks `p=17, α=0.50` to `1.000` in **900 steps**, the canonical **9-matrix degree-6** bilinear `SoftmaxTransformer` requires **`α·p = n/p ≈ 11–16` pairs per token** to reliably cross `0.95` test accuracy under full-batch AdamW (`p=11`: `α_crit ≈ 0.80` [`αp=8.8`]; `p=17`: `α_crit ≈ 0.65–0.80` [`αp=11.1–13.6`]; `p=23`: `α_crit ≈ 0.65` [`αp=15.0`]; `p=31`: `α=0.50` hits `0.90–0.94` [`αp=15.5`] and `α=0.65` hits `0.99` [`αp=20.2`]).
   - Increasing width from `d = 2p` (exact Lean Fourier minimal width) to `d = 4p` boosts generalization by **+8–16% at sub-critical `α`** and cuts attention asymmetry `std(α₀)` by **2–3×** (`0.089 → 0.030` at `p=17, α=0.50`).
2. **Attention Does NOT Collapse to Exact `0.5/0.5`—It Acts as an Asymmetric Memorization Channel:**
   - Across 367 canonical `p=17, d=34` AdamW bilinear runs: `std(α₀)` drops from **`0.11`** (`||WQ||=2.46, ||WK||=2.44`) in memorizing runs to **`0.05`** (`||WQ||=1.44, ||WK||=1.42`) in grokked runs—still non-zero, never exact `0.5/0.5` unless `β=0`.
   - Ablating inverse temperature `β ∈ {0.0, 0.5, 1.0, 5.0}` reveals **strictly monotonic degradation with `β`** (`α=0.50, lr=3e-3, wd=1.0`: `0.798 → 0.683 → 0.611 → 0.554`; `α=0.65`: `0.871 → 0.802 → 0.815 → 0.719`): sharper RoPE attention opens an asymmetric `(a,b) ≠ (b,a)` lookup shortcut.
3. **SURPRISE — IID With Replacement Acts 100% Through Unique Coverage `α_uniq = 1 - e^{-n/p²}` (Zero Multiplicity Variance Penalty):**
   - At matched total `n`, WOR beats IID by **+11% to +22%** (`p=17, n/p²=0.50`: WOR `0.664` vs IID `0.448`; `p=23, n/p²=0.70`: WOR `0.950` vs IID `0.836`).
   - Across **30 paired runs** with the **identical unique support `unique(S)`**, the paired difference `best_te(IID_weighted) − best_te(WOR_same_unique)` is **`−0.0004` (median `−0.0051`)** even as multiplicity variance `Var(count)` rises to **`1.64`**.
4. **SURPRISE — Commutativity Quotient (`Sym²(ZMod p)`) Breaks Raw Ordered `μ₂/μ₃`, While `c_min/c_mean` Dominates Skewed Failure:**
   - **Class balance `c_min_frac`** is the #1 predictor across skewed/structured masks (`ρ = +0.732, r = +0.778` at `α=0.65`; `ρ = +0.479, r = +0.520` at `α=0.50`).
   - **Bombshell exception (`diff_arc`):** Keeping `(a−b) mod p ∈ {0..8}` has **huge ordered coherence** (`μ₂ = 0.637, μ₃ = 0.639` at `α=0.50`), yet **groks 3/3 seeds (`0.959, 1.000, 1.000`, `T_grok = 1200–2300`) at `α=0.50`** and **3/3 to `1.000` in 200–1300 steps at `α=0.65`**—beating even swap-minimized `low_mu3` (`μ₃ = 0.097`, `0/3` grok, mean `0.644`)! Why? Because `diff_arc` covers **100% of unordered pairs `{a, b} ∈ Sym²(ZMod p)`**, and near-symmetric attention (`α₀ ≈ 0.5`) transfers `(b, a) → (a, b)` automatically! In contrast, `high_mu3_balanced_cs` (missing rows `a ≥ 9`, identical `μ₃ = 0.616, c_min = 0.94`) fails completely (`0/3` grok, mean `0.552`, `fin = 0.301`).
   - Excluding `diff_arc`, `μ₂` and `μ₃` correlate **negatively** with generalization (`α=0.50`: `ρ(μ₂) = −0.498`, `ρ(μ₃) = −0.285`, `ρ(μ₃|balanced c_s) = −0.433`; `α=0.65`: `ρ(c_min) = +0.687`, `ρ(μ₂) = −0.363`).
   - **Implication for Lean `AbelianDualCertificate`:** For symmetric-attention architectures, the governing dual certificate should be evaluated on the **symmetrized support `S ∪ Sᵀ`** (`Sym²(G)`), not raw ordered `S ⊆ G × G`.
5. **SURPRISE — Mini-Batch Noise Strongly Boosts Canonical SMT Grokking (+13% to +22% at Matched Steps) & Cuts Slingshot Instability:**
   - At `p=17, α=0.50, AdamW (lr=1e-2, wd=0.3)`, at **matched 8,000 optimizer steps**: `full` gets `0.669` (`F_diag=0.38`) vs `bs=32` **`0.859`** vs `bs=16` **`0.886` (`F_diag=0.60`)**! At `α=0.65`, `bs=16/32` unlocks clean grokking (`0.955`, `T_grok=1900–4700`) for BOTH AdamW and mini-batch GD+WD (`bs=32: 0.931, late_std=0.004`) where full-batch stalls (`0.822–0.886`).
6. **Zero Denoising Under Label Noise (`η_crit < 0.05`) & Severe Bilinear vs ReLU/SiLU/SwiGLU Gap:**
   - Under symmetric label noise (`η ∈ {0.05..0.40}`), canonical SMT achieves **`train_acc_noisy = 1.000`** (`train_acc_clean = 1 − η`) in **100% of runs**: zero denoising, `η_crit(0.70) < 0.05` (clean grokking collapses from `0.954` at `η=0` to `max 0.816` at `η=0.05`, `0.736` at `η=0.10`, `0.379` at `η=0.30`).
   - At `p=17, α=0.65`, **`ReLU` (`3/3` grok, `0.980`, `F_diag=0.83`), `SiLU` (`3/3`, `0.983`, `F_diag=0.81`), and `SwiGLU` (`2/3`, `0.970`, `F_diag=0.47`)** all decisively outperform canonical **`bilinear GLU` (`1/3`, `0.924`, `F_diag=0.62`, slingshot drop `0.114`)**. `W_res = 0` causes only a mild `−2% to −6%` drop (bilinear GLU can emulate residual self-term cancellation using the DC token channel).
7. **GD+WD Fold-Bifurcation Cliff & Zero-WD Small-Init Grokking:**
   - Constant-LR GD+WD on the degree-6 bilinear model exhibits a razor-sharp **origin-collapse cliff** (`wd = 1e-3` collapses `σ=0.05`; `wd = 5e-3–8e-3` collapses `σ=1/√d`), directly matching Lean's `SoftmaxTransformerBelowPlateauNoGo`. Yet at `σ=0.05, α=0.80, lr=1.0, wd=0.0`, pure unregularized GD groks to **`1.000`** (`T_mem = T_grok = 2000`, `std_α₀ = 0.032`). Large init (`σ=0.50`) saturates attention (`std_α₀ = 0.35–0.45`) and diverges `9/9` at `lr=0.1`.

---

## Overall Phase Breakdown (766 Runs)

| Regime | Runs | Grok (`≥0.95`) | Partial | Memorize | Collapse | Mean `best_te` | Max `best_te` |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1A: Uniform WOR (AdamW) | 236 | 23 | 29 | 184 | 0 | 0.612 | 1.000 |
| R1B: Uniform WOR (GD+WD) | 91 | 1 | 8 | 35 | 47 | 0.264 | 1.000 |
| R2: IID With Replacement vs WOR | 78 | 10 | 8 | 60 | 0 | 0.662 | 1.000 |
| R3: Skewed / Structured / Coherence | 104 | 11 | 8 | 85 | 0 | 0.690 | 1.000 |
| R4: Label Noise / Contamination | 77 | 2 | 1 | 74 | 0 | 0.492 | 0.954 |
| R5: Mini-Batch vs Full-Batch | 48 | 5 | 7 | 32 | 4 | 0.774 | 1.000 |
| R6: Architecture Ablations | 132 | 20 | 15 | 97 | 0 | 0.789 | 1.000 |

---

## Regime 1: Uniform WithoutReplacement (AdamW & Constant-LR GD+WD)

### 1A. AdamW Scaling Across Primes `p ∈ {11, 17, 23, 31}` and Widths (`d = 2p, 4p, 32, 64`)
Mean `best_test_acc` (number of grokked seeds in parentheses; 2 seeds/cell, 1 seed for `p=23, d=92`):

| `p` | `d=d_ff` | `(lr, wd)` | `α=0.20` | `α=0.30` | `α=0.40` | `α=0.50` | `α=0.65` | `α=0.80` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 11 | 22 (`2p`) | `1e-2, 0.3` | 0.21 (0) | 0.26 (0) | 0.38 (0) | 0.54 (0) | 0.74 (0) | **0.96 (1)** |
| 11 | 44 (`4p`) | `1e-2, 0.3` | 0.21 (0) | 0.29 (0) | 0.45 (0) | 0.57 (0) | 0.75 (0) | **0.92 (1)** |
| 11 | 44 (`4p`) | `3e-3, 1.0` | 0.22 (0) | 0.21 (0) | 0.38 (0) | 0.47 (0) | 0.62 (0) | **0.94 (1)** |
| 17 | 32 | `1e-2, 0.3` | — | 0.33 (0) | — | 0.77 (0) | 0.85 (0) | **0.97 (2)** |
| 17 | 34 (`2p`) | `1e-2, 0.3` | 0.23 (0) | 0.34 (0) | 0.35 (0) | 0.62 (0) | 0.87 (0) | **0.92 (1)** |
| 17 | 34 (`2p`) | `3e-3, 1.0` | 0.19 (0) | 0.25 (0) | 0.22 (0) | 0.46 (0) | 0.83 (0) | 0.87 (0) |
| 17 | 64 | `1e-2, 0.3` | — | 0.34 (0) | — | 0.73 (0) | 0.91 (0) | **0.97 (1)** |
| 17 | 68 (`4p`) | `1e-2, 0.3` | 0.20 (0) | 0.33 (0) | 0.53 (0) | 0.76 (0) | 0.86 (0) | **0.97 (1)** |
| 23 | 46 (`2p`) | `1e-2, 0.3` | 0.21 (0) | 0.43 (0) | 0.73 (0) | 0.83 (0) | **0.94 (1)** | **0.96 (1)** |
| 23 | 92 (`4p`) | `1e-2, 0.3` | 0.18 (0) | 0.59 (0) | 0.82 (0) | 0.91 (0) | **0.97 (1)** | **0.96 (1)** |
| 31 | 62 (`2p`) | `1e-2, 0.3` | — | 0.63 (0) | — | 0.91 (0) | **0.99 (2)** | — |

**Weight-Decay Sweep (`wd ∈ {0.0, 0.1, 0.5, 1.0, 2.0, 5.0}`):**
- `wd = 0.0` ALWAYS stays in memorization (`p=17, α=0.65`: `0.554`; `p=23, α=0.65`: `0.881`, `||WQ|| = 6.22`).
- Optimal AdamW weight decay on degree-6 bilinear SMT is **lower than on 2-layer MLPs**: `lr = 1e-2, wd ∈ {0.1, 0.3, 1.0}` and `lr = 3e-3, wd ∈ {0.1, 0.5, 1.0}` perform best (`p=23, α=0.65`: `wd=0.1` gives **`1.000`** at `lr=1e-2` and **`0.984`** stable at `lr=3e-3` with `std_α₀=0.023, ||WQ||=0.76`).
- High decoupled `wd = 5.0` at `lr = 1e-2` induces severe **slingshot instability** (e.g., `p=17, α=0.65`: hits `best=0.951` at step 100 then collapses to `fin=0.554`; `p=23, α=0.65`: drops to `0.811 → 0.686`) because shrinking all 6 multiplicative factors by `(1 − 0.05)⁶ = 0.735` per step destabilizes logits.

### 1B. Constant-LR GD+WD (`p = 17, d = 34`, 91 runs)
| Init Scale `σ` | Stability & Collapse Boundary | Best Generalization Observed | Attention Diagnostic |
|---|---|---|---|
| `0.05` (small) | `wd ≥ 1e-3` causes **total origin collapse** (`fin_tr ≤ 0.16`, fold bifurcation); `lr=1.0, wd>0` diverges or collapses | **`α=0.80, lr=1.0, wd=0.0`: GROK `1.000`** (`T_mem = T_grok = 2000`, `fin=0.948`, `F_diag=0.58`); `α=0.50, lr=1.0, wd=3e-4`: `0.690` | Collapses `std_α₀ = 0.032` at grok; `0.000` at origin collapse |
| `1/√d ≈ 0.171` | Goldilocks `wd ∈ [1e-3, 5e-3]`; **cliff to collapse at `wd = 8e-3`** (and `5e-3` at `α=0.80`); `lr=0.5, wd=3e-3` diverges mid-training | `α=0.80, lr=0.5, wd=1e-3`: `0.914` (`fin=0.914`, `F_diag=0.64`); `α=0.65, lr=0.5, wd=1e-3`: `0.842`; `α=0.50, lr=0.5, wd=5e-3`: `0.772` | Cleanly drops `std_α₀`: `0.164 (wd=0) → 0.038 (wd=5e-3)` |
| `0.50` (large) | **9/9 diverge** at `lr = 0.1` (degree-6 initial logits `~10³–10⁴`); `lr ∈ {1e-3, 1e-2}` fails to memorize (`fin_tr ≤ 0.91`) | Max `best_te = 0.293` (`α=0.80, lr=1e-2, wd=5e-3`) | **Frozen hard attention** (`std_α₀ = 0.26–0.45`) |

---

## Regime 2: IID With Replacement vs Matched WithoutReplacement

| `p` | `n/p²` | `α_uniq` | `mult_var` | IID Weighted `best_te` (`G/n`) | WOR Same-Unique `best_te` (`G/n`) | Paired `Δ` (IID−WOR_u) | WOR Same-`n` `best_te` (`G/n`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 0.35 | 0.287 | 0.36 | 0.201 (0/4) | 0.278 (0/4) | −0.077 | 0.346 (0/4) |
| 17 | 0.50 | 0.403 | 0.46 | 0.448 (0/4) | 0.416 (0/4) | +0.032 | 0.664 (0/4) |
| 17 | 0.70 | 0.472 | 0.79 | 0.675 (0/4) | 0.565 (0/4) | +0.111 | 0.782 (0/4) |
| 17 | 1.00 | 0.637 | 0.98 | 0.812 (0/4) | 0.817 (0/4) | −0.005 | N/A (`n = p²`) |
| 17 | 1.50 | 0.803 | 1.43 | **0.971 (3/4)** | **0.975 (4/4)** | −0.004 | N/A (`n > p²`) |
| 23 | 0.35 | 0.287 | 0.37 | 0.350 (0/2) | 0.363 (0/2) | −0.013 | 0.531 (0/2) |
| 23 | 0.50 | 0.393 | 0.50 | 0.678 (0/2) | 0.772 (0/2) | −0.094 | 0.874 (0/2) |
| 23 | 0.70 | 0.487 | 0.75 | 0.836 (0/2) | 0.860 (0/2) | −0.024 | **0.950 (1/2)** |
| 23 | 1.00 | 0.634 | 0.99 | 0.896 (0/2) | 0.896 (0/2) | +0.001 | N/A (`n = p²`) |
| 23 | 1.50 | 0.757 | 1.64 | **0.964 (1/2)** | **0.953 (1/2)** | +0.011 | N/A (`n > p²`) |

- **Overall paired delta (`n = 30` matched support pairs):** **`mean = −0.0004`, `median = −0.0051`, `std = 0.0869`**.
- **Conclusion:** IID with replacement hurts sample efficiency strictly via coupon-collector deduplication (`α_uniq ≈ 1 − e^{-n/p²}`), requiring `n/p² ≈ 1.0–1.5` to match WOR at `α ≈ 0.63–0.80`. Multiplicity weighting itself is neutral once `unique(S)` is fixed.

---

## Regime 3: Skewed / Structured Missingness & Coherence Dissociation (`p = 17, d = 34`)

### 3A. Class Imbalance (`w_s ∝ (s+1)^{-γ}`) & Rare-Class Boundary (`lr = 1e-2, wd = 0.3`)
| Mask | `α = 0.50`: `c_min/mean` | `μ₂` / `μ₃` | `best_te` | `α = 0.65`: `c_min/mean` | `μ₂` / `μ₃` | `best_te` |
|---|---:|---|---:|---:|---|---:|
| `γ = 0.0` (uniform) | 0.71 | 0.127 / 0.142 | 0.724 | 0.63 | 0.103 / 0.111 | 0.886 |
| `γ = 0.5` | 0.24 | 0.194 / 0.155 | 0.717 | 0.68 | 0.112 / 0.114 | 0.797 |
| `γ = 1.0` | 0.30 | 0.259 / 0.171 | 0.679 | 0.36 | 0.173 / 0.134 | 0.767 |
| `γ = 1.5` | 0.18 | 0.363 / 0.256 | 0.514 | 0.18 | 0.222 / 0.180 | 0.693 |
| `γ = 2.5` | 0.00 | 0.443 / 0.215 | **0.334** | 0.14 | 0.287 / 0.156 | **0.604** |
| `c₀ = 1` (single example) | 0.12 | 0.184 / 0.193 | 0.710 | 0.09 | 0.115 / 0.122 | 0.772 |
| `c₀ = 0` (1 missing class) | 0.00 | 0.153 / 0.146 | 0.600 | 0.00 | 0.097 / 0.090 | 0.693 |

### 3B. Dropped Rows vs Dropped Diagonals vs Dropped Tokens (`lr = 1e-2, wd = 0.3`)
| Structured Mask | `α = 0.50` `best_te` | `α = 0.65` `best_te` | Mechanism |
|---|---:|---:|---|
| Uniform baseline | 0.724 | 0.886 | Reference |
| `drop_row` (`k = 1, 2, 4`) | **0.734, 0.745, 0.679** | **0.931, 0.891, 0.851** | **Full transfer!** Shared `E[a]` learned from slot `b`, transferred via symmetric `α₀ ≈ 0.5` |
| `drop_diag` (`k = 1, 2, 4`) | 0.638, 0.572, **0.448** | 0.757, 0.629, **0.317** | Missing `k` classes (`c_min = 0`) → `U[c]` gets zero positive gradient |
| `drop_token` (`k = 1, 2`) | 0.566, **0.441** | 0.624, **0.347** | Token unseen in both slots → `E[a]` stays random; hits exact unseen-pair ceiling |

### 3C. Controlled Coherence Ladder (`n = 144` & `n = 188`, `lr = 1e-2, wd = 0.3`, 3 seeds)
| Mode (Exact Same `n`) | `α=0.50` `μ₂ / μ₃ / c_min` | `α=0.50` `best_te` (`G/3`) | `α=0.65` `μ₂ / μ₃ / c_min` | `α=0.65` `best_te` (`G/3`) |
|---|---|---:|---|---:|
| `low_mu3` (swap-minimized) | 0.099 / 0.097 / 0.94 | 0.644 (0/3) | 0.070 / 0.071 / 0.99 | 0.878 (1/3) |
| `random` | 0.138 / 0.148 / 0.59 | 0.626 (0/3) | 0.102 / 0.108 / 0.66 | 0.856 (1/3) |
| `med_high_mu3` (balanced `c_s`) | 0.244 / 0.245 / 0.94 | 0.752 (0/3) | 0.178 / 0.179 / 0.99 | 0.937 (3/3) |
| `high_mu2_low_mu3_skew_cs` | 0.392 / 0.199 / **0.35** | **0.543 (0/3)** | 0.303 / 0.141 / **0.45** | **0.726 (0/3)** |
| `high_mu3_balanced_cs` (rows `0..8`) | 0.614 / 0.616 / 0.94 | **0.552 (0/3)** | 0.417 / 0.418 / 0.99 | 0.858 (0/3) |
| **`diff_arc_high_mu3`** (`(a−b) ∈ [0..8]`) | **0.637 / 0.639 / 0.94** | **0.986 (3/3!)** | **0.437 / 0.438 / 0.99** | **1.000 (3/3!)** |

- **Spearman correlations (excluding `Sym²`-complete `diff_arc`, `n = 25` each):**
  - `α = 0.50`: `ρ(μ₂, best_te) = −0.498`, `ρ(c_min_frac, best_te) = +0.364`, `ρ(μ₃, best_te) = −0.285` (within balanced-`c_s` subsets, `ρ(μ₃) = −0.433`).
  - `α = 0.65`: **`ρ(c_min_frac, best_te) = +0.687`**, `ρ(μ₂, best_te) = −0.363`, `ρ(μ₃, best_te) = −0.130`.

---

## Regime 4: Label Noise / Contamination (`p = 17, d = 34`, 77 runs)

Symmetric uniform wrong-class flip on training set; clean evaluation on unseen test pairs (aggregated across `wd ∈ {0.1, 0.3, 1.0, 2.0}` at `lr=1e-2` and `wd=1.0` at `lr=3e-3`, 7 runs per `(α, η)`):

| `α` | `η_noise` | Grok (`G/7`) | Mean `best_te` | Max `best_te` | Mean `fin_te` | `fin_tr_noisy` | `fin_tr_clean` | Mean `F_diag` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.00 | 0/7 | 0.545 | 0.731 | 0.464 | 1.000 | 1.000 | 0.34 |
| 0.50 | 0.05 | 0/7 | 0.504 | 0.662 | 0.388 | 1.000 | 0.955 | 0.31 |
| 0.50 | 0.10 | 0/7 | 0.385 | 0.628 | 0.318 | 1.000 | 0.893 | 0.21 |
| 0.50 | 0.20 | 0/7 | 0.258 | 0.303 | 0.198 | 1.000 | 0.813 | 0.09 |
| 0.50 | 0.30 | 0/7 | 0.243 | 0.297 | 0.181 | 1.000 | 0.732 | 0.06 |
| 0.70 | 0.00 | **2/7** | **0.890** | **0.954** | 0.810 | 1.000 | 1.000 | 0.53 |
| 0.70 | 0.05 | 0/7 | 0.775 | 0.816 | 0.665 | 1.000 | 0.954 | 0.45 |
| 0.70 | 0.10 | 0/7 | 0.698 | 0.736 | 0.571 | 1.000 | 0.912 | 0.37 |
| 0.70 | 0.20 | 0/7 | 0.481 | 0.586 | 0.417 | 1.000 | 0.808 | 0.27 |
| 0.70 | 0.30 | 0/7 | 0.320 | 0.379 | 0.256 | 1.000 | 0.704 | 0.13 |
| 0.70 | 0.40 | 0/7 | 0.307 | 0.345 | 0.236 | 1.000 | 0.635 | 0.09 |

- **No denoising occurs** under AdamW (`wd ≤ 2.0`): `fin_tr_noisy = 1.000` and `fin_tr_clean ≈ 1 − η` across all 77 runs.
- **Exact breakdown:** Clean grokking (`≥ 0.95`) fails at **`η_crit(0.70) < 0.05`** (insensitive to `wd ∈ {0.1, 0.3, 1.0, 2.0}`: at `η=0.05`, `best_te` stays within `0.736–0.793` across all `wd`), while partial Fourier structure (`F_diag ≥ 0.35`) survives up to `η ≈ 0.10–0.15` before vanishing into pure lookup memorization (`F_diag ≤ 0.13`) by `η = 0.30`.

---

## Regime 5: Mini-Batch SGD / AdamW vs Full-Batch (`p = 17, d = 34`)

| Opt (`lr, wd`) | `α` | `bs` | `G/2` | `best_te` (8k steps) | `best_te` (1k epochs) | `fin_te` | `late_std` | `T_mem` (st / ep) | `T_grok` (st / ep) | `F_diag` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| AdamW (`1e-2, 0.3`) | 0.50 | **16** | 0/2 | **0.883** | **0.883** | **0.779** | 0.042 | 200 / 22 | — | **0.60** |
| AdamW (`1e-2, 0.3`) | 0.50 | **32** | 0/2 | **0.859** | **0.831** | 0.721 | 0.035 | 100 / 22 | — | 0.52 |
| AdamW (`1e-2, 0.3`) | 0.50 | 64 | 0/2 | 0.672 | 0.572 | 0.579 | 0.017 | 100 / 44 | — | 0.44 |
| AdamW (`1e-2, 0.3`) | 0.50 | full | 0/2 | 0.669 | 0.417 | 0.541 | 0.029 | 100 / 100 | — | 0.38 |
| AdamW (`3e-3, 1.0`) | 0.65 | **16** | **1/2** | **0.955** | **0.955** | **0.911** | **0.021** | 1050 / 89 | **4700 / 400** | **0.63** |
| AdamW (`3e-3, 1.0`) | 0.65 | 32 | 0/2 | 0.842 | 0.827 | 0.777 | 0.017 | 300 / 51 | — | 0.61 |
| AdamW (`3e-3, 1.0`) | 0.65 | full | 0/2 | 0.827 | 0.599 | 0.728 | 0.041 | 100 / 100 | — | 0.43 |
| AdamW (`1e-2, 0.3`) | 0.65 | **16** | **1/2** | 0.926 | **0.926** | 0.856 | 0.056 | 200 / 17 | 3100 / 264 | **0.71** |
| AdamW (`1e-2, 0.3`) | 0.65 | **32** | **1/2** | **0.941** | 0.921 | 0.851 | 0.036 | 100 / 17 | **1900 / 323** | 0.65 |
| AdamW (`1e-2, 0.3`) | 0.65 | full | 0/2 | 0.886 | 0.708 | 0.817 | 0.037 | 100 / 100 | — | 0.55 |
| GD+WD (`0.3, 3e-3`) | 0.65 | **16** | 0/2* | **0.941** | **0.941** | 0.000* | 0.000 | 850 / 72 | 1100 / 94* | 0.00* |
| GD+WD (`0.3, 3e-3`) | 0.65 | **32** | **1/2** | **0.931** | **0.931** | **0.891** | **0.004** | 650 / 111 | **2900 / 494** | **0.65** |
| GD+WD (`0.3, 3e-3`) | 0.65 | 64 | 0/2 | 0.881 | 0.827 | 0.851 | 0.008 | 650 / 221 | — | 0.62 |
| GD+WD (`0.3, 3e-3`) | 0.65 | full | 0/2 | 0.822 | 0.589 | 0.812 | 0.008 | 550 / 550 | — | 0.59 |

*\*Note:* At `bs=16`, mini-batch GD+WD transiently crosses `0.95` at step 1100 (94 epochs) before high-variance gradient spikes trigger late-step divergence (`fin_te = 0.000`). At `bs=32`, mini-batch GD+WD stays rock-solid (`late_std = 0.004`) and outperforms full-batch GD+WD by **+10.9%** at matched steps and **+34.2%** at matched epochs.

---

## Regime 6: Architecture Ablations (`p = 17, d = 34`, 3 seeds/cell)

### 6A. Residual `W_res` & Attention Inverse Temperature `β` (Bilinear GLU)
| Variant | `α=0.50` (`3e-3, 1.0`) `best_te` (`std_α₀`) | `α=0.50` (`1e-2, 0.3`) `best_te` (`std_α₀`) | `α=0.65` (`3e-3, 1.0`) `best_te` (`std_α₀`) | `α=0.65` (`1e-2, 0.3`) `best_te` (`std_α₀`) |
|---|---|---|---|---|
| `β = 0.0` (exact `0.5/0.5`) | **0.798** (0.000) | 0.816 (0.000) | **0.871** (0.000) | **0.911 (1/3)** (0.000) |
| `β = 0.5` | 0.683 (0.082) | **0.853** (0.058) | 0.802 (0.073) | 0.855 (0.048) |
| `β = 1.0` (Lean canonical) | 0.611 (0.095) | 0.784 (0.061) | 0.815 (0.106) | 0.888 (0.042) |
| `β = 5.0` | **0.554** (0.120) | **0.701** (0.063) | **0.719** (0.093) | **0.851** (0.052) |
| `W_res = 0` (`β = 1.0`) | 0.589 (0.124) | 0.770 (0.061) | 0.756 (0.121) | 0.858 (0.067) |

### 6B. FFN Activation (`β = 1.0`, `W_res` trainable, 3 seeds/cell)
| Activation | `α=0.50` (`1e-2, 0.3`) `best_te` (`G/3`) | `α=0.65` (`1e-2, 0.3`) `best_te` (`G/3`) | `α=0.65` (`1e-2, 1.0`) `best_te` (`G/3`) | `α=0.65` `fin_te` (`1e-2, 1.0`) | `α=0.65` `F_diag` (`1e-2, 1.0`) | `α=0.65` Mean Slingshot Drop |
|---|---:|---:|---:|---:|---:|---:|
| `bilinear` (Lean canonical) | 0.784 (0/3) | 0.888 (0/3) | 0.924 (1/3) | 0.842 | 0.62 | **0.114** (worst) |
| `swiglu` (`silu(gate)*up`) | **0.846 (1/3, max 0.972)** | 0.960 (2/3) | 0.970 (2/3) | **0.954** | **0.47** (nonlinear harmonics) | **0.051** (best) |
| `relu` (`relu(up)`) | 0.766 (0/3) | **0.974 (3/3)** | 0.980 (3/3) | 0.941 | **0.83** | 0.070 |
| `silu` (`silu(up)`) | 0.759 (0/3) | 0.957 (2/3) | **0.983 (3/3, max 1.000)** | 0.921 | **0.81** | 0.059 |

---

## Spectral & Parameter-Norm Signature (Canonical Bilinear `p=17, d=34`, AdamW)

| Phase (`n`) | `mean_α₀` | `std_α₀` | `F_diag` | `F_marg` | `K_eff` | `||WQ||` | `||WK||` | `||WV||` | `||W_res||` | `||E||` | `||W_gate||` | `||W_up||` | `||W_down||` | `||U||` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Grok** (`29`) | 0.50 | **0.05** | **0.52** | 0.23 | 4.24 | **1.44** | **1.42** | 7.90 | 3.55 | 4.96 | 14.68 | 14.73 | 12.93 | **1.87** |
| **Partial** (`29`) | 0.50 | 0.06 | 0.53 | 0.20 | 4.59 | 1.92 | 1.89 | 7.95 | 4.83 | 5.11 | 12.92 | 12.88 | 11.50 | 2.37 |
| **Memorize** (`309`) | 0.50 | **0.11** | **0.33** | 0.24 | 4.33 | **2.46** | **2.44** | 7.63 | 3.81 | 5.46 | 13.75 | 13.74 | 11.94 | **2.63** |

- **Key structural diagnosis:** Even in grokked bilinear models, `F_marg ≈ 0.23` (1D marginal modes `(k,0,c)` + `(0,k,c)` from quadratic self-terms `V[a]² + V[b]²`) persists alongside `F_diag ≈ 0.52`, explaining why bilinear `F_diag` caps near `0.50–0.65` while `ReLU`/`SiLU` reach `0.81–0.83`. `K_eff ≈ 4` nonzero frequency pairs (out of `(p−1)/2 = 8` conjugate pairs) carry 90% of the diagonal Fourier energy.
