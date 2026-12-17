# Phase 1 Empirical Map: Standard Small 1-Layer Transformers on Modular Addition Across Sampling Regimes

**Subagent B (Standard Transformer Empirical Mapper)** · **Total runs:** 184 (`grok`: 27, `partial`: 81, `memorize`: 63, `collapse`: 13)  
**Machine-readable results:** `standard_tf_results.json` · **Scripts:** `run_std_tf_sweep.py`, `followup_std_tf.py`

---

## 1. Architecture & Measurement Protocol

- **Primary (`StdCausalTF`)**: 3-token input `[a, b, =]` (vocab $p+1$), token embedding $E \in \mathbb{R}^{(p+1)\times d}$ ($\mathcal{N}(0, d^{-1/2})$ init), positional encoding (`learned_pos` $\mathcal{N}(0, d^{-1/2})$, `RoPE`, or `none`), 1-layer causal MHA ($H \in \{1, 4\}$, $W_Q, W_K, W_V, W_O$, scale $1/\sqrt{d/H}$, residual $h_1 = x + \mathrm{Attn}(\mathrm{norm}_1(x))$), FFN ($h_2 = h_1 + \mathrm{FFN}(\mathrm{norm}_2(h_1))$, default $d_{\text{ff}} = 2d$, spot-checked $4d$; `ReLU`, `GELU`, `SiLU`, `SwiGLU`, `QuadGLU` $= W_d((W_g h) \odot (W_u h))$, and `QuadMLP` $= W_2((W_1 h)^2)$), Norm $\in \{\text{none}, \text{LayerNorm}, \text{RMSNorm}\}$, linear unembedding $U \in \mathbb{R}^{p\times d}$ at pos 2 (`=`), Cross-Entropy loss, `AdamW` ($\beta_1=0.9, \beta_2=0.98$) + `SGD` (momentum $0.9$).
- **Secondary (`Std2TokTF`)**: 2-token input `[a, b]` (vocab $p$), readout at pos 1 (causal) or pos 0 (non-causal) to bridge directly to Subagent A's 2-token Lean `SoftmaxTransformer`.
- **Phase labels**: `grok` (`final_test_acc >= 0.95`), `partial` (`0.30 <= final_test_acc < 0.95` or `best_test_acc >= 0.90` — catches norm slingshot crashes), `memorize` (`final_train_acc >= 0.90` and `final_test_acc < 0.30`), `collapse` (`final_train_acc < 0.90` and `final_test_acc < 0.30`).
- **Spectral diagnostics (over all $p^2$ pairs)**: $F_{\text{diag}}$ = fraction of class-centered 3D DFT logit energy on additive diagonal modes $(k, k, -k)$ ($k=1\dots p-1$); $K_{\text{eff}}$ = minimum number of frequency pairs $k \in \{1, \dots, (p-1)/2\}$ capturing $\ge 90\%$ of diagonal energy; $\mathrm{PR}_{\text{diag}} = (\sum E_k)^2 / \sum E_k^2$.
- **Sampling sufficient statistics**: $\alpha = |S|/p^2$, $\alpha_{\text{uniq}} = |\mathrm{unique}(S)|/p^2$, $c_{\min}/\bar c$ on clean target counts $c=(a+b)\bmod p$, full 2D Fourier coherence $\mu_{2D} = \max_{(k_a,k_b)\neq(0,0)} |\widehat M[k_a,k_b]|/|S|$, additive-diagonal coherence $\mu_{\text{diag}} = \max_{k\neq 0} |\widehat M[k,k]|/|S|$.

---

## 2. Headline Empirical Laws (Executive Summary)

1. **Dual Attention Mechanism (`H=1` Constant "Pizza" vs. `H=4` Anti-Phase Fourier "Clock")**:
   - With **$H=1$**, attention collapses to **nearly constant positional averaging** $[0.49, 0.49, 0.02]$ (`std_a = 0.008–0.035`), delegating 100% of trigonometric multiplication to the FFN (in 2-token `H=1`, $\|W_Q\|=\|W_K\|=1.31$, `std_a = 0.008`).
   - With **$H=4$**, head-averaged attention *looks* constant (`mean = [0.50, 0.50, 0.00]`, `std_meanhead = 0.016–0.044`), **but every individual head exhibits massive input-dependent Fourier routing** (`std_perhead = 0.31–0.38`, near the binary max $0.50$). 2D FFT of $\alpha_{h,a}(a,b)$ proves each head computes $\sigma(A\cos(\omega_{k_h} a + \phi_h) - A\cos(\omega_{k_h} b + \phi_h))$ with exact swap symmetry (`|α_a(a,b) - α_b(b,a)| = 0.0003–0.0037`) and **anti-phase head pairing** (e.g., heads 0–1 on $k=2$, heads 2–3 on $k=5$, matching logit $K_{\text{eff}}=2$), cancelling in the head average while producing quadratic cross-terms inside attention itself!
2. **Prime Scaling of Critical Coverage $\alpha_c(p) \sim C \frac{\log p}{p}$**:
   - Across $p \in \{11, 17, 23, 31, 53\}$, $\alpha_c(p)$ decreases monotonically from $>0.70$ ($p=11$) $\to \sim 0.60$ ($p=17$) $\to \sim 0.50$ ($p=23$) $\to \sim 0.45$ ($p=31$) $\to \sim 0.35\text{–}0.40$ ($p=53$, where $\alpha=0.40$ groks to $1.000$ in $600$ steps!), following $n_c(p) \approx (3.5\text{–}4.8)\,p\log p$.
3. **AdamW Collapse Threshold $wd_{\text{crit}}$ is `lr`-Invariant, While Clock Speed Scales as $1/(lr \cdot wd)$**:
   - For `norm=none` at $p=23, d=64, \alpha=0.50$, both `lr=3e-3` and `lr=1e-3` collapse at the **exact same $wd_{\text{crit}} \approx 10\text{–}15$** (`wd=15`: `tr=0.466, fte=0.276` at `3e-3` vs `tr=0.470, fte=0.287` at `1e-3`), because AdamW's stationary weight scale $\|\theta\|_\infty \sim 1/wd$ cancels `lr`, whereas `lr` sets the timescale $T_{\text{grok}} \propto (lr \cdot wd)^{-1}$.
4. **Normalization (`LayerNorm` / `RMSNorm`) Breaks Weight-Decay Homogeneity $\to$ Lower $wd_{\text{opt}}$ & Slingshot Crashes**:
   - `LN` and `RMS` grok at **10× smaller `wd`** (`LN` groks to $0.993$ at `wd=0.3`, where `none` is still memorizing at $0.060$), **but** 0-homogeneity drives $\|E\|$ down $7\text{–}14\times$ ($5.70 \to 0.40\text{–}0.81$) and $\|P\|$ down $10\text{–}70\times$ ($1.47 \to 0.02\text{–}0.15$). At `lr=3e-3, wd >= 2.0`, both suffer severe **slingshot crashes** (`LN wd=2.0`: `bte=0.970 -> fte=0.309`; `RMS nodecay wd=4.0`: `ng=41.61`, `bte=0.993 -> fte=0.241`), and both collapse completely at `wd=10.0` (earlier than `none`). Excluding norm gains from WD (`decay_norm=False`) makes gains explode (`ng = 24.4–41.6`) and worsens slingshots; lowering `lr=1e-3` suppresses slingshots.
5. **Sampling Geometry Law — Both $\alpha_{\text{uniq}}$, $c_{\min}/\bar c$, AND $\mu_{2D}$ Matter Independently**:
   - **IID With Replacement** tracks **unique coverage** $\alpha_{\text{uniq}} = 1 - e^{-n/p^2}$, NOT $n/p^2$: at $n/p^2=0.50$ ($\alpha_{\text{uniq}}=0.393$) it fails ($0.031$), and grokking turns on at $n/p^2=0.70$ ($\alpha_{\text{uniq}}=0.495$, $T_{\text{grok}}=800$, `fte=0.985`).
   - **Shared $E$ vs Untied $U$ Asymmetry**: Dropping an entire row (`a=0` unseen as first arg) STILL groks to **`1.000` on the unseen row** (shared $E$ transfers Fourier coordinates from slot $b$ to slot $a$; even dropping 11 rows reaches `unseen=0.723`!). Dropping both `a=0` & `b=0` gives `unseen=0.000`. Dropping even 1 target anti-diagonal (`c=0`) yields `seen=0.984` but **`unseen=0.000`** because untied $U[c]$ never gets a positive gradient.
   - **$\mu_{2D}$ vs $\mu_{\text{diag}}$ Separation (`diffband` counterexample)**: Training on $((a-b)\bmod 23) < 11$ has perfect row/col/class balance ($c_{\min}/\bar c = 1.00, \mu_{\text{diag}} = 0.000, \alpha_{\text{uniq}}=0.478$) yet $\mu_{2D}=0.666 \implies$ **`0.000` test accuracy** and spontaneous head-symmetry breaking (`hA = [0.91, 0.05, 0.04, 0.91]`). Conversely, balanced random sampling (`beta=0.0, mu_diag=0.028`) speeds up grokking **$3.75\times$** ($T_{\text{grok}}=800$ vs $3000$).
6. **Mini-Batch Shifts the Entire `(wd_min, wd_opt, wd_crit)` Curve Leftward**:
   - At `wd=1.0` (sub-optimal for full-batch, `fte=0.325` after 8k steps), **`bs=64` groks to `1.000` in 3,900 steps (`945.5` epochs, $>8.5\times$ fewer epochs than full-batch)**. At `wd=4.0` (optimal for full-batch), smaller batches push the model past $wd_{\text{crit}}$ into monotonic degradation (`bs=128: 0.506 -> bs=64: 0.366 -> bs=32: 0.279 -> bs=16: 0.064 collapse`).
7. **Label Noise Fragility ($\eta_{\text{crit}} \approx 0.05\text{–}0.10$)**:
   - Under Cross-Entropy at `wd=4.0`, the network memorizes **100% of corrupted labels** (`peak_noisy_mem = final_noisy_mem = 1.0`) across all $\eta \in [0.05, 0.40]$; clean test accuracy falls steeply (`α=0.50`: $1.00 \to 0.679$ at $\eta=0.05 \to 0.491$ at $0.10 \to 0.030$ at $0.15$). Raising `wd=7.0` at $\alpha=0.70$ triggers slight late denoising (`n_pk=0.889 -> n_fin=0.833` at $\eta=0.05$) without restoring clean grokking (`fte=0.673`).

---

## 3. Regime 1 — Uniform Without Replacement (`p`, `α`, `d`, `H`, `wd`, `lr`, `SGD`)

### 3.1 Prime × Coverage Phase Matrix (`d=64, H=4, d_ff=128, norm=none, lr=3e-3, wd=4.0`)

| Prime $p$ ($p^2$) | $\alpha=0.20$ | $\alpha=0.30$ | $\alpha=0.40$ | $\alpha=0.50$ | $\alpha=0.65$ | $\alpha=0.80$ | Est. $\alpha_c(p)$ | $n_c / (p\log p)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **11** (121) | mem `0.11` | mem `0.01` | mem `0.04` | mem `0.30` (`0.72` @wd2) | par `0.52` (`Fd=.60`) | par `0.92` (`K=1`) | `~0.75–0.85` | `~3.6` |
| **17** (289) | mem `0.05` | mem `0.02` | mem `0.01` | par `0.50` (`Fd=.53`) | **grok `1.00`** ($T_g=600$) | **grok `0.98`** ($T_g=600$) | `~0.55–0.62` | `~3.5` |
| **23** (529) | mem `0.03` | mem `0.02` | mem `0.12` (`Fd=.43`) | **grok `1.00`** ($T_g=3000$; s2:`0.03`) | par `0.91` (`Fd=.67`) | **grok `0.95`** ($T_g=200$) | `~0.50` | `~3.7` |
| **31** (961) | mem `0.02` | mem `0.08` | mem `0.02` | **grok `1.00`** ($T_g=800$) | **grok `1.00`** ($T_g=200$) | **grok `0.98`** ($T_g=200$) | `~0.43–0.48` | `~4.2` |
| **53** (2809) | mem `0.02` | mem `0.05` | **grok `1.00`** ($T_g=600$, `Fd=.94`) | **grok `0.96`** ($T_g=900$) | — | — | `~0.34–0.39` | `~4.8` |

*Note on $p=11$ and $p=23$ boundary variance*: At $p=11$ ($n \le 97$), single-frequency lock-in ($K_{\text{eff}}=1$) caps test accuracy around $0.64\text{–}0.92$ at both `wd=4.0` and `wd=2.0`. At $p=23, \alpha=0.50$ (right on the critical cliff), seed 42 groks cleanly ($1.000, F_{\text{diag}}=0.98$) while seed 137 stays in memorization ($0.034$) within 5k steps (note seed 137 also had worse class balance $c_{\min}/\bar c = 0.44, \mu_{\text{diag}}=0.095$ vs seed 42's $0.52, 0.074$).

### 3.2 Width $d$ × Heads $H$ Scaling (`p=23, wd=4.0, lr=3e-3, norm=none`)

| Config | $\alpha=0.35$ (`fte`, `Fd`, `sH`) | $\alpha=0.50$ (`phase`, `Tm`, `Tg`, `bte / fte`, `Fd`, `K`, `sM / sH`) |
|---|---|---|
| `d=32, H=1` | mem `0.111`, `Fd=0.05`, `sH=0.195` | **collapse** `tr=0.720`, `fte=0.136`, `Fd=0.04`, `sH=0.270` |
| `d=32, H=4` | mem `0.073`, `Fd=0.10`, `sH=0.361` | mem `Tm=800`, `fte=0.113`, `Fd=0.07`, `sM=0.161 / sH=0.403` |
| `d=64, H=1` | mem `0.151`, `Fd=0.03`, `sH=0.166` | partial `Tm=200`, `0.936 / 0.917`, `Fd=0.83`, `K=2`, **`sM=0.031 / sH=0.031`** |
| `d=64, H=4` | mem `0.029`, `Fd=0.03`, `sH=0.332` | **grok** `Tm=200, Tg=3000`, `1.000 / 1.000`, `Fd=0.98`, `K=2`, **`sM=0.040 / sH=0.310`** |
| `d=64, H=4, d_ff=256` | — | partial (`wd=4.0`: `0.868`, `Fd=0.77`, `K=3`; `wd=2.0`: `0.155`) |
| `d=128, H=1` | mem `0.215`, `Fd=0.07`, `sH=0.118` | partial `Tm=100`, `0.887 / 0.838`, `Fd=0.67`, `K=3`, **`sM=0.028 / sH=0.028`** |
| `d=128, H=4` | mem `0.070`, `Fd=0.14`, `sH=0.329` | partial `Tm=75`, `0.936 / 0.936`, `Fd=0.83`, `K=2`, **`sM=0.040 / sH=0.299`** |

**Capacity threshold**: $d=32$ fails to grok at $p=23, \alpha=0.50$ (`wd=4.0` even collapses `d=32, H=1` to `tr=0.720`); $d \ge 64$ cleanly supports the Fourier circuit ($K_{\text{eff}} = 2\text{–}3$).

### 3.3 Weight Decay × Learning Rate Phase Curve & `SGD+WD` (`p=23, d=64, H=4, α=0.50, norm=none`)

| `wd` | `AdamW lr=3e-3` (`phase`, `Tm`, `Tg`, `tr`, `bte/fte`, `te_loss`, `Fd`, `K`) | `AdamW lr=1e-3` (`phase`, `Tm`, `Tg`, `tr`, `bte/fte`, `te_loss`, `Fd`, `K`) |
|---:|---|---|
| **0.0** | mem `Tm=100`, `tr=1.00`, `0.049/0.034`, `L=131.9`, `Fd=0.03` | mem `Tm=200`, `tr=1.00`, `0.023/0.007`, `L=120.2`, `Fd=0.02` |
| **0.1** | mem `Tm=100`, `tr=1.00`, `0.053/0.045`, `L=48.8`, `Fd=0.04` | — |
| **0.3** | mem `Tm=100`, `tr=0.996`, `0.083/0.060`, `L=30.4`, `Fd=0.09` | mem `Tm=200`, `tr=1.00`, `0.023/0.007`, `L=40.1`, `Fd=0.03` |
| **1.0** | par `Tm=100`, `tr=1.00`, `0.325/0.325`, `L=8.73`, `Fd=0.33` | mem `Tm=200`, `tr=1.00`, `0.023/0.007`, `L=23.3`, `Fd=0.05` |
| **2.0** | par `Tm=100, Tg=3500`, `tr=1.00`, `0.966/0.947`, `L=0.52`, `Fd=0.62` | mem `Tm=300`, `tr=1.00`, `0.034/0.034`, `L=37.2`, `Fd=0.09` |
| **3.0** | **grok** `Tm=100, Tg=2900`, `tr=1.00`, `0.966/0.966`, `L=1.03`, `Fd=0.69` | — |
| **4.0** | **grok** `Tm=200, Tg=3000`, `tr=1.00`, **`1.000/1.000`**, `L=0.000`, **`Fd=0.98`** | — |
| **5.0** | par `Tm=200`, `tr=1.00`, `0.913/0.875`, `L=0.52`, `Fd=0.66, K=1` | par `Tm=300`, `tr=1.00`, `0.906/0.891`, `L=0.82`, `Fd=0.66, K=3` |
| **7.0** | par `Tm=300`, `tr=1.00`, `0.453/0.442`, `L=2.84`, `Fd=0.72, K=1` | — |
| **10.0** | par `Tm=None`, `tr=0.852`, `0.755/0.645`, `L=1.41`, `Fd=0.71, K=1` (`am=[.33,.33,.33]`) | par `Tm=None`, `tr=0.913`, `0.528/0.502`, `L=1.71`, `Fd=0.66, K=1` |
| **15.0** | **collapse** `tr=0.466`, `0.276/0.276`, `L=2.28`, `Fd=0.51` | **collapse** `tr=0.470`, `0.298/0.287`, `L=2.35`, `Fd=0.43` |
| **25.0** | — | **collapse** `tr=0.114`, `0.049/0.034`, `L=3.27`, `Fd=0.02` (`am=[.33,.33,.33]`) |

- **Identified boundaries (`AdamW, norm=none`)**: $wd_{\min} \approx 1.0\text{–}2.0$ (within 8k steps at `lr=3e-3`), $wd_{\text{opt}} \approx 3.0\text{–}4.0$ (at `lr=3e-3`; `~5.0` at `lr=1e-3`), and **`lr`-invariant $wd_{\text{crit}} \approx 10\text{–}15$** (memorization breaks at `wd=10`, collapse by `wd=15`).
- **`SGD + momentum=0.9` spot checks (`6k steps`)**: `lr=0.05, wd=0.0` memorizes (`Tm=700, fte=0.159, Fd=0.15`); **`lr=0.05, wd=1e-3` strongly partially groks** (`Tm=900, fte=0.853, Fd=0.69, K=1, sM=0.051, sH=0.306` — same anti-phase 4-head routing!); `wd >= 3e-3` (`lr=0.05` or `0.1`) collapses completely to `tr=0.064, am=[.33,.33,.33]`. Thus coupled L2 `SGD` has an ultra-narrow window ($wd_{\text{opt}} \sim 10^{-3}$, $wd_{\text{crit}} < 3\times 10^{-3}$ — ~3,000× smaller than decoupled AdamW).

---

## 4. Regime 2 — IID With Replacement vs. Without Replacement (`p=23, d=64, wd=4.0`)

| $n / p^2$ | Realized $\alpha_{\text{uniq}}$ | IID With Replacement (`phase`, `Tg`, `fte`, `Fd`, $\mu_{2D}$) | Matched-$\alpha_{\text{uniq}}$ WO (`phase`, `Tg`, `fte`, `Fd`, $\mu_{2D}$) | Equal-$n$ WO (`phase`, `fte`) | IID Seed 2 (`phase`, `fte`, $\alpha_{\text{uniq}}$) |
|---:|---:|---|---|---|---|
| **0.35** | `0.285` | mem (`fte=0.018`, `Fd=0.03`, $\mu_{2D}=.220$) | mem (`fte=0.050`, `Fd=0.02`, $\mu_{2D}=.183$) | mem (`0.029`) | mem (`0.029`, `0.291`) |
| **0.50** | `0.393` | mem (`fte=0.031`, `Fd=0.33`, $\mu_{2D}=.155$) | mem (`fte=0.062`, `Fd=0.05`, $\mu_{2D}=.128$) | **grok (`1.000`)** | mem (`0.147`, `0.382`) |
| **0.70** | `0.495` | **grok** ($T_g=800$, `fte=0.985`, `Fd=0.85`, $\mu_{2D}=.126$) | **grok** ($T_g=3200$, `fte=1.000`, `Fd=0.90`, $\mu_{2D}=.105$) | par (`0.912` @`0.70`) | partial (`0.696`, `0.497`) |
| **1.00** | `0.614` | **grok** ($T_g=1700$, `fte=0.976`, `Fd=0.70`, $\mu_{2D}=.105$) | par (`fte=0.632`, `Fd=0.54`, $\mu_{2D}=.095$) | — | — |
| **1.50** | `0.777` | **grok** ($T_g=500$, `fte=1.000`, `Fd=0.88`, $\mu_{2D}=.093$) | **grok** ($T_g=1600$, `fte=1.000`, `Fd=0.95`, $\mu_{2D}=.057$) | — | — |

**Conclusion**: IID-with-replacement fails at equal $n/p^2=0.50$ (`fte=0.031` vs `1.000` for WO) because birthday collisions shrink $\alpha_{\text{uniq}}$ to $1 - e^{-0.50} \approx 0.393 < \alpha_c$. At matched $\alpha_{\text{uniq}} \approx 0.50$ ($n/p^2 = 0.70$), IID crosses the exact same phase transition and groks cleanly ($0.976\text{–}1.000$, even $3\text{–}4\times$ faster in $T_g$ than matched WO!).

---

## 5. Regime 3 — Skewed & Structured Missingness (`p=23, d=64, α ≈ 0.50, wd=4.0`)

| Subset Family | Run | $\alpha_{\text{uniq}}$ | $c_{\min}/\bar c$ | $\mu_{2D}$ | $\mu_{\text{diag}}$ | Phase | `fte` | `seen / unseen` | $F_{\text{diag}}$ | `hA` (per-head $\bar\alpha_a$) |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| **Baseline** | `uniform_wo (a50)` | `0.499` | `0.52` | `0.099` | `0.074` | **grok** | `1.000` | — ($T_g=3000$) | `0.98` | `[.49, .50, .50, .50]` |
| **Class skew** | `skew_beta0.0` (bal.) | `0.499` | `0.96` | `0.100` | `0.028` | **grok** | **`1.000`** | `1.00 / 1.00` ($T_g=800$) | `0.95` | `[.50, .50, .50, .50]` |
| | `skew_beta1.5` | `0.499` | `0.44` | `0.145` | `0.145` | mem | `0.211` | `0.24 / 0.16` | `0.21` | `[.31, .52, .53, .71]` |
| | `skew_beta3.0` | `0.499` | `0.17` | `0.337` | `0.337` | partial | `0.860` | `0.89 / 0.82` | `0.91` | `[.49, .50, .50, .50]` |
| | `skew_beta5.0` | `0.499` | `0.00` | `0.404` | `0.404` | mem | `0.245` | `0.35 / 0.12` | `0.25` | `[.50, .50, .50, .50]` |
| | `skew_beta8.0` | `0.499` | `0.00` | `0.507` | `0.507` | mem | `0.162` | `0.28 / 0.05` | `0.07` | `[.50, .50, .50, .50]` |
| **Drop rows/cols** | `drop_1row (a=0)` | `0.499` | `0.52` | `0.114` | `0.070` | **grok** | **`1.000`** | **`1.00 / 1.00`** ($T_g=2700$) | `0.97` | `[.50, .50, .49, .50]` |
| | `drop_3rows (a<3)` | `0.499` | `0.78` | `0.183` | `0.060` | partial | `0.672` | `0.73 / 0.51` | `0.39` | `[.50, .50, .50, .50]` |
| | `drop_1row_1col` | `0.499` | `0.52` | `0.089` | `0.068` | partial | `0.464` | `0.56 / 0.00` | `0.20` | `[.50, .50, .50, .50]` |
| | `drop_11rows (a<11)` | `0.499` | `0.87` | `0.610` | `0.018` | partial | `0.732` | `0.92 / 0.72` | `0.29` | `[.41, .41, .41, .41]` |
| **Drop anti-diag** | `drop_1antidiag (c=0)` | `0.499` | `0.00` | `0.095` | `0.095` | partial | `0.898` | **`0.984 / 0.000`** | `0.84` | `[.50, .50, .49, .50]` |
| | `drop_3antidiag` | `0.499` | `0.00` | `0.168` | `0.168` | partial | `0.660` | `0.893 / 0.000` | `0.53` | `[.51, .50, .50, .49]` |
| | `drop_6antidiag` | `0.499` | `0.00` | `0.323` | `0.323` | partial | `0.377` | `0.787 / 0.000` | `0.33` | `[.50, .49, .50, .49]` |
| **2D coherence** | `low_mu2d` (greedy) | `0.499` | `0.87` | **`0.075`** | `0.041` | **grok** | **`0.989`** | — ($T_g=4500$) | `0.91` | `[.50, .49, .49, .51]` |
| | `high_mu2d_quadrant` | `0.501` | `0.09` | `0.405` | `0.405` | mem | **`0.000`** | — | `0.05` | `[.36, .40, .41, .41]` |
| | `high_mu2d_diffband` | `0.478` | **`1.00`** | **`0.666`** | **`0.000`** | mem | **`0.000`** | — (`sH=0.016`) | `0.30` | **`[.91, .05, .04, .91]`** |
| | `high_mu2d_sumhalf` | `0.478` | `0.00` | `0.666` | `0.666` | collapse | `0.000` | `tr=0.091` | `0.00` | `[.33, .33, .33, .33]` |

**Key structural takeaways**:
- **Zero-shot row transfer via shared $E$**: `drop_1row` hits `1.000` on unseen row `a=0` because token `0` is still embedded via slot `b`; `drop_1row_1col` kills token `0` in both slots $\implies$ `unseen=0.000`.
- **Anti-diagonal impossibility under untied $U$**: Even when the internal Fourier circuit forms cleanly (`drop_1antidiag`: $F_{\text{diag}}=0.84$, `seen=0.984`), unseen output classes get `0.000` because $U[c]$ only receives negative repulsion + WD.
- **Independent necessity of $\mu_{2D}$**: `diffband` ($((a-b)\bmod p)<11$) has **perfect** class/row/col balance ($c_{\min}/\bar c=1.00, \mu_{\text{diag}}=0.000$) yet fails completely (`fte=0.000`) because its $\mu_{2D}=0.666$ breaks $(a,b)$ swap symmetry and locks heads into asymmetric slot-copying (`[.91, .05, .04, .91]`).

---

## 6. Regime 4 — Label Noise / Contamination (`p=23, d=64, H=4, norm=none, lr=3e-3`)

| $\alpha$ | `wd` | $\eta_{\text{noise}}$ | Phase | `tr_obs` | `tr_clean` | `peak_noisy_mem` | `final_noisy_mem` | `best_te` | `final_te` | $F_{\text{diag}}$ | $K_{\text{eff}}$ |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.50** | 4.0 | `0.00` | **grok** | `1.000` | `1.000` | — | — | `1.000` | **`1.000`** | `0.98` | 2 |
| **0.50** | 4.0 | `0.05` | partial | `1.000` | `0.951` | `1.000` | `1.000` | `0.683` | `0.679` | `0.56` | 2 |
| **0.50** | 4.0 | `0.10` | partial | `0.996` | `0.898` | `1.000` | `1.000` | `0.498` | `0.491` | `0.50` | 2 |
| **0.50** | 4.0 | `0.15` | mem | `1.000` | `0.849` | `1.000` | `1.000` | `0.038` | `0.030` | `0.11` | 2 |
| **0.50** | 4.0 | `0.20` | mem | `1.000` | `0.799` | `1.000` | `1.000` | `0.042` | `0.042` | `0.03` | 6 |
| **0.50** | 4.0 | `0.30` | mem | `1.000` | `0.701` | `1.000` | `1.000` | `0.045` | `0.026` | `0.02` | 6 |
| **0.70** | 4.0 | `0.00` | partial | `1.000` | `1.000` | — | — | `0.924` | `0.912` | `0.52` | 1 |
| **0.70** | 4.0 | `0.05` | partial | `1.000` | `0.951` | `1.000` | `1.000` | `0.717` | `0.698` | `0.50` | 3 |
| **0.70** | 4.0 | `0.10` | mem | `1.000` | `0.900` | `1.000` | `1.000` | `0.264` | `0.239` | `0.37` | 1 |
| **0.70** | 4.0 | `0.20` | mem | `1.000` | `0.800` | `1.000` | `1.000` | `0.182` | `0.119` | `0.21` | 2 |
| **0.70** | 4.0 | `0.30` | mem | `1.000` | `0.700` | `1.000` | `1.000` | `0.119` | `0.082` | `0.16` | 2 |
| **0.70** | 4.0 | `0.40` | mem | `1.000` | `0.600` | `1.000` | `1.000` | `0.038` | `0.006` | `0.06` | 3 |
| **0.70** | 7.0 | `0.05` | partial | `0.992` | `0.960` | `0.889` | `0.833` | `0.711` | `0.673` | `0.63` | 1 |
| **0.70** | 7.0 | `0.10` | partial | `0.951` | `0.865` | `0.946` | `0.892` | `0.352` | `0.327` | `0.44` | 2 |
| **0.70** | 7.0 | `0.20` | mem | `1.000` | `0.800` | `1.000` | `1.000` | `0.226` | `0.214` | `0.35` | 1 |
| **0.70** | 7.0 | `0.30` | mem | `0.992` | `0.705` | `0.991` | `0.973` | `0.176` | `0.151` | `0.23` | 1 |

**Critical noise threshold**: $\eta_{\text{crit}} < 0.05$ for full grokking ($>0.95$) and $\eta_{\text{crit}}^{\text{partial}} \approx 0.10\text{–}0.15$ for any nontrivial generalization ($>0.30$). Unlike smooth-loss / over-regularized denoising regimes, standard CE + AdamW memorizes 100% of corrupted points at `wd=4.0` (`n_fin=1.0`), and even near collapse (`wd=7.0`) only un-memorizes ~5–6% of corrupted points (`n_pk=0.889 -> n_fin=0.833`).

---

## 7. Regime 5 — Mini-Batch vs. Full-Batch (`p=23, d=64, α=0.50, n_tr=264, lr=3e-3`)

| `wd` | `batch_size` | Phase | $T_{\text{mem}}$ (steps / epochs) | $T_{\text{grok}}$ (steps / epochs) | `tr_acc` | `best_te` | `final_te` | $F_{\text{diag}}$ |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **1.0** | `16` | partial | `5200` / `315.2` | — | `0.913` | `0.940` | `0.845` | `0.86` |
| **1.0** | `32` | partial | `2500` / `303.0` | — | `1.000` | `0.936` | `0.936` | `0.58` |
| **1.0** | **`64`** | **grok** | `1100` / `266.7` | **`3900` / `945.5`** | `1.000` | **`1.000`** | **`1.000`** | `0.85` |
| **1.0** | `128` | mem | `800` / `387.9` | — | `1.000` | `0.098` | `0.083` | `0.22` |
| **1.0** | `full` (264) | partial | `100` / `100.0` | `>8000` / `>8000` | `1.000` | `0.325` | `0.325` | `0.33` |
| **2.0** | `16` | partial | — | — | `0.462` | `0.396` | `0.321` | `0.59` |
| **2.0** | `32` | partial | — | — | `0.568` | `0.457` | `0.404` | `0.69` |
| **2.0** | `64` | partial | `2200` / `533.3` | — | `0.981` | `0.875` | `0.807` | `0.63` |
| **2.0** | `128` | partial | `900` / `436.4` | — | `1.000` | `0.770` | `0.728` | `0.68` |
| **2.0** | `full` (264) | partial | `100` / `100.0` | `3500` / `3500` | `1.000` | `0.966` | `0.947` | `0.62` |
| **4.0** | `16` | **collapse** | — | — | `0.080` | `0.064` | `0.064` | `0.03` |
| **4.0** | `32` | **collapse** | — | — | `0.352` | `0.366` | `0.279` | `0.83` |
| **4.0** | `64` | partial | — | — | `0.557` | `0.453` | `0.366` | `0.66` |
| **4.0** | `128` | partial | — | — | `0.746` | `0.589` | `0.506` | `0.64` |
| **4.0** | `full` (264) | **grok** | `200` / `200.0` | `3000` / `3000` | `1.000` | **`1.000`** | **`1.000`** | `0.98` |

**Unified mechanism**: In AdamW, mini-batch gradient variance enters $\sqrt{v_t} \approx \sqrt{\mathbb{E}[g]^2 + \mathrm{Var}(g)}$, attenuating the effective signal step while leaving deterministic decay $-\eta\lambda\theta$ untouched. Hence mini-batch noise **amplifies effective weight decay**: at low `wd=1.0`, `bs=64` accelerates grokking $>8.5\times$ in epochs ($>2\times$ in steps); at full-batch-optimal `wd=4.0`, mini-batching pushes the network directly into collapse.

---

## 8. Architecture Axes (`p=23, α=0.50, d=64`)

### 8.1 Normalization (`none` vs `LayerNorm` vs `RMSNorm`, `lr=3e-3` & `1e-3`, `decay_norm` ablation)

| `wd` (`lr=3e-3`) | `none` (`bte / fte`, `Tg`, `‖E‖`, `‖P‖`) | `LayerNorm` (`bte / fte`, `Tg`, `‖E‖`, `ng`) | `RMSNorm` (`bte / fte`, `Tg`, `‖E‖`, `ng`) |
|---:|---|---|---|
| **0.1** | mem `0.053 / 0.045` | mem `0.098 / 0.098` | mem `0.121 / 0.121` |
| **0.3** | mem `0.083 / 0.060` | **grok `0.993 / 0.993`** (`Tg=4900`, `‖E‖=.81`, `ng=2.77`) | par `0.807 / 0.736` |
| **1.0** | par `0.325 / 0.325` | par `0.947 / 0.947` | par `0.932 / 0.909` (`‖E‖=.99`, `ng=1.90`) |
| **2.0** | par `0.966 / 0.947` (`Tg=3500`) | **slingshot** `0.970 -> 0.309` (`Tg=1900`, `‖E‖=.59`) | **slingshot** `0.898 -> 0.653` |
| **4.0** | **grok `1.000 / 1.000`** (`Tg=3000`, `‖E‖=5.70`, `‖P‖=1.47`) | **slingshot** `0.966 -> 0.660` (`Tg=1100`, `‖E‖=.53`) | **slingshot** `0.955 -> 0.792` (`Tg=4700`, `‖E‖=.40`) |
| **5.0** | par `0.913 / 0.875` | **slingshot** `0.883 -> 0.521` | **slingshot** `0.898 -> 0.691` |
| **10.0** | par `0.755 / 0.645` (`tr=0.852`) | **collapse** `0.287 / 0.023` (`Q=K=V=O=0.00`) | **collapse** `0.181 / 0.064` |

- **Excluding norm gains from WD (`decay_norm=False`) worsens instability**: `LN nodec wd=1.0` hits `bte=0.996 -> fte=0.947` with norm gain exploding to `ng = 24.36`; `RMS nodec wd=4.0` hits `Tg=600, bte=0.993 -> fte=0.241` with **`ng = 41.61`**!
- **Lowering `lr=1e-3` tames slingshots** (`6k` steps): `LN wd=3.0` rises smoothly (`bte=fte=0.891`, zero crash); `RMS wd=3.0` reaches `0.913 -> 0.872`.

### 8.2 Positional Encoding (`learned_pos` vs `RoPE` vs `none_pos`)

| Variant | Phase | `Tm` / `Tg` | `bte / fte` | $F_{\text{diag}}$ / $K$ | `attn_mean` | `sM / sH` |
|---|---|---:|---:|---:|---|---:|
| `learned_pos` (`H=4, none, wd=4`) | **grok** | `200 / 3000` | `1.000 / 1.000` | `0.98 / 2` | `[.50, .50, .01]` | `0.040 / 0.310` |
| `RoPE` (`H=4, none, wd=4`) | partial | `200 / —` | `0.509 / 0.509` | `0.46 / 1` | `[.49, .50, .01]` | `0.101 / 0.378` |
| `RoPE` (`H=4, none, wd=2`) | partial | `100 / 4200` | `0.966 / 0.936` | `0.80 / 3` | `[.49, .50, .01]` | `0.044 / 0.344` |
| `RoPE` (`H=1, none, wd=4`) | partial | `200 / —` | `0.940 / 0.924` | `0.83 / 3` | `[.49, .49, .03]` | **`0.035 / 0.035`** |
| `RoPE` (`H=4, LN, wd=1`) | **grok** | `50 / 2000` | `0.981 / 0.962` | **`0.92 / 2`** | `[.46, .46, .08]` | `0.047 / 0.256` |
| **`no_pos_enc`** (`H=4, none, wd=4`) | **grok** | `200 / 2900` | **`1.000 / 1.000`** | `0.77 / 2` | `[.49, .49, .02]` | `0.052 / 0.305` |

**Insight**: Positional encoding is **unnecessary** for commutative `[a, b, =]` (`no_pos_enc` groks to `1.000` in 2,900 steps — matching `learned_pos`!) because token `=` already distinguishes the readout slot. `RoPE` breaks $(a,b)$ symmetry slightly in $q\cdot k$ (making `none, wd=4` harder) yet pairs cleanly with `LN, wd=1.0` (`grok 0.962, Fd=0.92`).

### 8.3 FFN Nonlinearity (`ReLU` vs `GELU` vs `SiLU` vs `SwiGLU` vs `QuadGLU` vs `QuadMLP`, `norm=none`)

| FFN | Best `wd` tested | Phase | `Tm` / `Tg` | `bte / fte` | $F_{\text{diag}}$ / $K$ | Other `wd` trajectory (`fte`) |
|---|---:|---|---:|---:|---:|---|
| **ReLU** | `4.0` | **grok** | `200 / 3000` | **`1.000 / 1.000`** | `0.98 / 2` | `wd2:.947, wd3:.966, wd5:.875, wd10:.645` |
| **GELU** | `4.0` | **grok** | `200 / 4300` | `0.951 / 0.951` | `0.70 / 2` | `wd2:.117` (slower than ReLU) |
| **SiLU** | `2.0` | **grok** | `300 / 2100` | **`1.000 / 0.985`** | `0.65 / 2` | `wd4:.781` (lower $wd_{\text{opt}}$ than ReLU) |
| **SwiGLU** | `4.0` | partial | `200 / 4600` | `0.951 / 0.940` | `0.48 / 1` | `wd1:.540, wd2:.521, wd8:.838, wd12:.374` |
| **QuadGLU** | `2.0` | partial | `100 / —` | `0.834 / 0.819` | `0.75 / 1` | `wd0.5:.215, wd1:.619, wd4:.777, wd8:.694, wd12:.743` |
| **QuadMLP** | `4.0` | partial | `200 / —` | `0.947 / 0.864` | `0.52 / 2` | `wd1:.698, wd2:.807` |

**Insight**: Multiplicative/quadratic FFNs (`SwiGLU`, `QuadGLU`, `QuadMLP`) show **much earlier partial generalization at low `wd=1.0`** (`fte = 0.54–0.70` vs ReLU `0.325`) AND **higher collapse resistance at `wd=12.0`** (`QuadGLU tr=0.852, fte=0.743` vs ReLU `wd=15` collapse), yet plain `ReLU`/`SiLU` reach cleaner $1.000$ multi-frequency grokking ($K_{\text{eff}}=2$) within 5k steps because gated quadratic FFNs frequently lock onto a single frequency ($K_{\text{eff}}=1$).

### 8.4 Sequence Length Bridge: 3-Token `[a, b, =]` vs. 2-Token `[a, b]` (`Std2TokTF`)

| Sequence / Readout | Config | Phase | `Tm` / `Tg` | `bte / fte` | $F_{\text{diag}}$ / $K$ | `attn_mean` | `sM / sH` |
|---|---|---|---:|---:|---:|---|---:|
| `3tok [a,b,=]` pos 2 | `H=4, none, wd=4` | **grok** | `200 / 3000` | `1.000 / 1.000` | `0.98 / 2` | `[.50, .50, .01]` | `0.040 / 0.310` |
| **`2tok [a,b]` pos 1 (causal)** | `H=4, none, wd=4` | **grok** | **`100 / 800`** | **`0.993 / 0.993`** | `0.69 / 2` | `[.53, .47]` | `0.016 / 0.299` |
| `2tok [a,b]` pos 1 (causal) | `H=4, none, wd=2` | **grok** | `75 / 1200` | `0.993 / 0.977` | `0.61 / 2` | `[.53, .47]` | `0.015 / 0.323` |
| `2tok [a,b]` pos 1 (causal) | `H=1, none, wd=4` | partial | `200 / 900` | `0.951 / 0.943` | `0.88 / 2` | `[.51, .49]` | **`0.008 / 0.008`** |
| `2tok [a,b]` pos 1 (causal) | `H=4, LN, wd=1` | partial | `50 / —` | `0.751 / 0.725` | `0.47 / 2` | `[.50, .50]` | `0.020 / 0.076` |
| `2tok [a,b]` pos 0 (non-causal) | `H=4, none, wd=2` | partial | `75 / 2900` | `0.989 / 0.943` | `0.79 / 2` | `[.47, .53]` | `0.020 / 0.338` |
| `2tok [a,b]` pos 0 (non-causal) | `H=1, none, wd=4` | partial | `200 / —` | `0.928 / 0.898` | `0.80 / 2` | `[.48, .52]` | **`0.013 / 0.013`** |
| `2tok` pos 1 $\alpha$-sweep | $\alpha = 0.30 / 0.40 / 0.65$ | mem / mem / **grok** | `100 / Tg=200 (@.65)` | `.013 / .085 / 1.000` | `.01 / .28 / .99` | `[.53, .47]` | `0.016 / 0.319` |

**Bridge to Subagent A**: Removing token `=` preserves the **exact same phase boundary** ($\alpha_c \approx 0.50$ at $p=23$: `0.30` and `0.40` memorize, `0.50` groks in 800 steps — **3.75× faster than 3-token** — and `0.65` groks in 200 steps with $F_{\text{diag}}=0.99$!). Remarkably, `2tok` does NOT attend `[1, 0]` to copy the other token onto the residual stream; instead it attends slightly asymmetrically `[0.53, 0.47]` (pos 1) or `[0.47, 0.53]` (pos 0) while preserving the exact `H=1` constant (`sH=0.008–0.013`) vs `H=4` anti-phase Fourier router (`sH=0.299–0.338`) dichotomy.

---

## 9. Deep Attention & Weight-Norm Anatomy

### 9.1 2D-FFT Decomposition of $\alpha_{h, a}(a, b)$ (`p=23, α=0.50, wd=4.0, norm=none`)

| Model | Head | $\bar\alpha_a$ | $\mathrm{std}(\alpha_a)$ | $E_{\text{pure-}a}$ | $E_{\text{pure-}b}$ | $E_{\text{diff}}$ | $E_{\text{sum}}$ | Swap Err $|\alpha_a(a,b)-\alpha_b(b,a)|$ | Top 2D DFT Modes $(k_a, k_b, \text{share})$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`H=1`** (`te=0.917`) | `h=0` | `0.489` | **`0.031`** | `0.522` | `0.478` | `0.000` | `0.000` | `0.0006` | `(18,0): .111`, `(5,0): .111`, `(0,5): .102` |
| **`H=4`** (`te=1.000`) | `h=0` | `0.496` | **`0.311`** | `0.486` | `0.470` | `0.000` | `0.000` | `0.0025` | `(2,0): .206`, `(21,0): .206`, `(0,21): .199` |
| | `h=1` | `0.498` | **`0.318`** | `0.493` | `0.469` | `0.000` | `0.000` | `0.0037` | `(21,0): .242`, `(2,0): .242`, `(0,21): .230` |
| | `h=2` | `0.497` | **`0.319`** | `0.489` | `0.474` | `0.000` | `0.000` | `0.0003` | `(18,0): .237`, `(5,0): .237`, `(0,5): .230` |
| | `h=3` | `0.497` | **`0.299`** | `0.489` | `0.473` | `0.000` | `0.000` | `0.0005` | `(5,0): .164`, `(18,0): .164`, `(0,5): .159` |
| | **Head Avg** | `0.497` | **`0.044`** | — | — | — | — | — | Anti-phase pairs `{0,1}` ($k=2$) and `{2,3}` ($k=5$) cancel! |

### 9.2 Frobenius Norm Signatures Across Regimes

| Run | Phase | `fte` | $\|E\|$ | $\|P\|$ | $\|W_Q\|$ | $\|W_K\|$ | $\|W_V\|$ | $\|W_O\|$ | $\|\mathrm{FFN}\|$ | $\|U\|$ | `norm_g` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wd=0.0 (none)` | memorize | `0.034` | `11.28` | `2.76` | `9.73` | `8.56` | `15.61` | `16.17` | `24.18` | `8.17` | — |
| `wd=4.0 (none, H=4)` | **grok** | `1.000` | `5.70` | `1.47` | `4.13` | `3.86` | `7.52` | `7.55` | `12.15` | `5.49` | — |
| `wd=4.0 (none, H=1)` | partial | `0.917` | `3.33` | `0.78` | `6.78` | `1.86` | `8.17` | `8.60` | `15.04` | `5.35` | — |
| `2tok pos1 (none, H=1)` | partial | `0.943` | `5.68` | `0.34` | **`1.31`** | **`1.31`** | `8.26` | `8.35` | `12.89` | `6.42` | — |
| `wd=10.0 (none)` | edge | `0.645` | `1.68` | `0.00` | `2.41` | `3.82` | `6.14` | `6.12` | `10.70` | `3.31` | — |
| `LN wd=0.3` | **grok** | `0.993` | **`0.81`** | **`0.15`** | `8.76` | `3.79` | `1.51` | `1.87` | `14.03` | `5.20` | `2.77` |
| `LN wd=4.0` | slingshot | `0.660` | **`0.53`** | **`0.06`** | `6.35` | `4.10` | `1.14` | `1.21` | `10.27` | `3.19` | `1.75` |
| `LN wd=10.0` | collapse | `0.023` | `0.18` | `0.18` | `0.00` | `0.00` | `0.00` | `0.00` | `2.70` | `0.53` | `0.17` |
| `LN nodec wd=1.0` | slingshot | `0.947` | `0.75` | `0.12` | `3.56` | `1.15` | `0.92` | `0.98` | `8.38` | `1.90` | **`24.36`** |
| `RMS nodec wd=4.0` | slingshot | `0.241` | `0.49` | `0.08` | `1.67` | `0.81` | `0.54` | `0.71` | `20.07` | `1.12` | **`41.61`** |
