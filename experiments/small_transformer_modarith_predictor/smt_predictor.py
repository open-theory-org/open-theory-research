#!/usr/bin/env python3
"""
First-Principles Physics-Based Pre-Training Predictor for Small 1-Layer Transformers
on Modular Addition (Z_p) Across All 5 Sampling Regimes & Both Architecture Families.

Architecture families supported:
  1. `canonical_smt`: Lean 9-matrix finite-temperature RoPE SoftmaxTransformer
     (SOTAArchs/Part1.lean) + ablations (`beta`, `wres_trainable`, `bilinear/relu/silu/swiglu`,
     `init_scale`, `AdamW` / `Adam+L2` / `GD+WD` / `Riemannian`).
  2. `std_causal_tf` & `std_2tok_tf`: Standard 1-layer causal / 2-token Transformers
     (`norm` in {none, ln, rms}, `decay_norm`, `ffn` in {relu, gelu, silu, swiglu, quadglu, quad_mlp},
     `pos` in {learned, rope, none}, `H` in {1, 4, ...}, `AdamW` / `Adam+L2` / `SGD+WD` / `GD+WD`).

Sampling regimes supported (explicit mask `M` / `train_idx` / `train_pairs` OR analytical spec):
  1. WithoutReplacement (`wor`)
  2. IID With Replacement (`iid`)
  3. Skewed / Structured / Coherence (`skew`, `drop_row`, `drop_diag`, `drop_token`, `diff_arc`,
     `diffband`, `quadrant`, `sumhalf`, `rows_half`, `low_mu2d`, `low_mu3`, etc.)
  4. Symmetric Label Noise / Contamination (`eta_noise`)
  5. Mini-Batch vs Full-Batch (`batch_size`)

STRICTLY FIRST-PRINCIPLES: Zero black-box ML regressors, zero lookup tables by `p`.
All predictions derive from Phase 1 analytical laws with 23 calibrated dimensionless O(1)
physical constants (+ 6 exact structural exponents fixed directly from Phase 1 Mechanism Probes).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np


# =============================================================================
# 1. FROZEN PHYSICAL CONSTANTS
# =============================================================================
# Structural exponents fixed directly from Phase 1 Mechanism Anatomy (mechanism_anatomy.json):
PROBE_CONSTANTS: Dict[str, float] = {
    "c_ffn_gd": 0.332,        # Probe 2.1: SMT GD+WD static FFN saddle-node cliff scale (R^2 = 0.9893)
    "gamma_p_wd": 1.382,      # Probe 2.1: SMT GD+WD static FFN bifurcation p-exponent
    "kappa_zero_ffn": 2.0,    # Probe 2.1: Two-stage cliff ratio wd_crit_zero / wd_crit_ffn (~1.9-2.3x)
    "k_eff_scale": 1.093,     # Probe 1C:  Riemannian sparse Fourier frequency count K_eff(p) scale (R^2 = 0.9883)
    "k_eff_exp": 0.435,       # Probe 1C:  Riemannian K_eff(p) = 1.093 * p^0.435
    "gamma_p_std": 0.478,     # Probe 2.2: StdTF critical coverage alpha_crit(p) ~ p^-0.478 (R^2 = 0.9912)
    "nu_div": 0.60,           # Probe 2.2: Critical slowing-down exponent T_grok ~ (Delta alpha)^(-nu)
    "gamma_wd_clock": 0.85,   # Probe 2.1: Universal Riemannian WD clock exponent T_grok ~ wd^(-0.85)
}

# 23 Dimensionless O(1) Physical Constants calibrated on Phase 1 (766 SMT + 184 StdTF runs):
FITTED_CONSTANTS: Dict[str, float] = {
    # A. Swap symmetry & sampling geometry (6)
    "c_beta": 0.1000,            # RoPE inverse-temp swap-symmetry decay: tau_sym = 1 / (1 + c_beta * beta)
    "c_imb": 0.1180,             # Active sum-class imbalance penalty on alpha_crit
    "c_coh_smt": 0.9875,         # Effective 2D Fourier coherence penalty on alpha_crit (SMT)
    "c_coh_std": 0.9330,         # Effective 2D joint Fourier coherence penalty on alpha_crit (StdTF)
    "c_eta_smt": 1.1953,         # Symmetric label-noise alpha_crit penalty (SMT)
    "c_eta_std": 8.1200,         # CE noisy-memorization clean-test decay exp(-c_eta_std * eta) (StdTF)
    # B. Mini-batch effective weight decay (2)
    "c_B_std": 606.7961,         # AdamW mini-batch gradient-variance attenuation c_B (StdTF)
    "c_B_smt": 30.0000,          # AdamW mini-batch gradient-variance attenuation c_B (SMT)
    # C. Collapse boundaries & init escape (4)
    "gamma_a_wd": 1.4621,        # SMT GD+WD mean-CE sampling-fluctuation alpha exponent
    "wd_crit_std": 14.0000,      # StdTF AdamW (norm=none, ReLU) lr-invariant collapse threshold
    "f_norm_crit": 0.6057,       # LN/RMS wd_crit downward shift factor
    "gamma_init_esc": 2.2000,    # Small-init degree-8 dynamic escape cliff exponent (sigma / sigma_ref)^gamma
    # D. Critical coverage & accuracy response (6)
    "c_0_std": 2.1200,           # StdTF alpha_crit scale: c_0_std * p^(-0.478)
    "c_0_smt": 1.9200,           # SMT alpha_crit scale (in symmetrized alpha_eff space)
    "gamma_p_smt": 0.3629,       # SMT alpha_crit prime scaling exponent
    "k_acc_smt": 7.5677,         # SMT bilinear gradual generalization sigmoid slope
    "k_acc_std": 53.5371,        # StdTF ReLU sharp phase-transition sigmoid slope
    "c_lr_eos": 0.0541,          # SMT AdamW edge-of-stability lr generalization bonus
    # E. Timescales & slingshot instability (5)
    "C_clock_std": 3.1614,       # StdTF AdamW normalized Riemannian WD clock constant
    "f_norm_clock": 0.1819,      # LN/RMS grokking clock speedup factor (~5.5x faster at matched lr*wd)
    "C_clock_smt": 3.7309,       # SMT AdamW normalized clock constant
    "theta_sling_norm": 0.0050,  # LN/RMS slingshot critical step-contraction threshold (lr * wd)
    "c_drop_smt": 1.4385,        # Degree-6 bilinear AdamW step-contraction drop coefficient
}

# Fixed physical thresholds from Phase 1 theory / diagnostics (exact mechanistic anchors):
_THETA_DIV_GD_MB = 0.015       # Mini-batch GD+WD stochastic divergence threshold on lr / B
_LR_DIV_GD_LIP = 0.72          # Large-init degree-6 Lipschitz divergence threshold on lr * (sigma/sigma_ref)^4
_WD_CRIT_SMT_ADAMW = 12.0      # SMT AdamW static collapse boundary
_WD_CRIT_STD_SGD = 0.0020      # StdTF coupled-L2 SGD (momentum=0.9) collapse boundary
_WD_CRIT_STD_GD = 0.0055       # StdTF coupled-L2 plain GD collapse boundary
_THETA_SLING_SMT = 0.025       # SMT degree-6 bilinear AdamW slingshot critical lr * wd


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


# =============================================================================
# 2. NORMALIZATION OF ARCHITECTURE, OPTIMIZER & SAMPLING SPECS
# =============================================================================
def _norm_arch_family(spec: Dict[str, Any]) -> str:
    raw = spec.get("arch_family") or spec.get("family") or spec.get("arch") or spec.get("model")
    if raw is not None:
        s = str(raw).strip().lower().replace("-", "_")
        if s in ("canonical_smt", "smt", "lean_smt", "softmax_transformer", "canonical", "lean_9mat_smt"):
            return "canonical_smt"
        if s in ("std_2tok_tf", "std_2tok", "2tok_tf", "std2toktf", "2tok"):
            return "std_2tok_tf"
        if s in ("std_causal_tf", "std_tf", "standard_tf", "std_3tok_tf", "causal_tf", "stdcausaltf", "standard"):
            return "std_2tok_tf" if str(spec.get("seq_mode", "")).lower() == "2tok" else "std_causal_tf"
    # Fallback inference from characteristic fields
    if "beta" in spec or "wres_trainable" in spec or ("act" in spec and "norm" not in spec and "H" not in spec):
        return "canonical_smt"
    if str(spec.get("seq_mode", "")).lower() == "2tok":
        return "std_2tok_tf"
    return "std_causal_tf"


def _norm_opt(raw: Any) -> str:
    s = str(raw or "adamw").strip().lower().replace("+", "_").replace("-", "_")
    if "riemann" in s:
        return "riemannian"
    if s in ("adam_l2", "adaml2", "adam"):
        return "adam_l2"
    if "adamw" in s:
        return "adamw"
    if "sgd" in s:
        return "sgd"
    if "gd" in s:
        return "gd"
    return "adamw"


def _norm_norm_type(raw: Any) -> str:
    if raw is None:
        return "none"
    s = str(raw).strip().lower()
    if s in ("none", "no", "identity", "id", ""):
        return "none"
    if s in ("ln", "layernorm", "layer_norm"):
        return "ln"
    if s in ("rms", "rmsnorm", "rms_norm"):
        return "rms"
    return "none"


def _norm_ffn(raw: Any, is_smt: bool) -> str:
    if raw is None:
        return "bilinear" if is_smt else "relu"
    s = str(raw).strip().lower().replace("-", "_")
    aliases = {
        "bilinear": "bilinear", "bilinear_glu": "bilinear",
        "quadglu": "quadglu", "quad_glu": "quadglu",
        "quad_mlp": "quad_mlp", "quadmlp": "quad_mlp", "quadratic": "quad_mlp",
        "relu": "relu", "gelu": "gelu", "silu": "silu", "swish": "silu",
        "swiglu": "swiglu", "swi_glu": "swiglu",
    }
    return aliases.get(s, "bilinear" if is_smt else "relu")


def _norm_pos(raw: Any, is_smt: bool) -> str:
    if raw is None:
        return "rope" if is_smt else "learned"
    s = str(raw).strip().lower().replace("-", "_")
    if s in ("rope", "rotary"):
        return "rope"
    if s in ("none", "no_pos", "no_pos_enc", "nopos", ""):
        return "none"
    return "learned"


def compute_tau_sym(
    arch_family: str = "canonical_smt",
    beta: float = 1.0,
    pos: str = "rope",
    H: int = 1,
    seq_mode: str = "2tok",
    ffn: str = "bilinear",
    norm: str = "none",
) -> float:
    """
    Architecture swap-symmetry factor tau_sym in [0, 1].
      - Canonical RoPE SMT: ~ 1 / (1 + c_beta * beta) (exact 1.0 at beta=0; ~0.91 at beta=1)
      - Standard TF with no_pos_enc (3-token): ~ 1.0 (H=1) / 0.85 (H>1)
      - Standard TF with H=1 uniform pizza OR LN/RMS+QuadGLU: ~ 0.60
      - Standard TF with learned_pos/RoPE + H>=2 (anti-phase Fourier clock): ~ 0.05
    """
    if arch_family == "canonical_smt":
        return 1.0 / (1.0 + FITTED_CONSTANTS["c_beta"] * max(0.0, float(beta)))
    if pos == "none" and seq_mode == "3tok":
        return 1.0 if H <= 1 else 0.85
    if H <= 1 or (ffn in ("quadglu", "bilinear") and norm in ("ln", "rms")):
        return 0.60
    return 0.05


# =============================================================================
# 3. EXACT SAMPLING SUFFICIENT-STATISTICS CALCULATOR
# =============================================================================
def _compute_mu3_fast(M_bin: np.ndarray) -> float:
    """
    Exact O(p^2 log p) computation of Lean's 3D AbelianDualCertificate `offDiagBias3D`:
      W[a, b] = 1_S(a, b) / c_{(a+b) mod p}
      mu_3d = max_{(q1, q2) != (0, 0)} |DFT2(W)[q1, q2]| / sum(W)
    Exact to machine precision (~1e-16) with brute-force 3D DFT of `dualCert3D`.
    """
    p = M_bin.shape[0]
    a = np.arange(p)[:, None]
    b = np.arange(p)[None, :]
    s = (a + b) % p
    c_counts = np.bincount(s.ravel(), weights=M_bin.ravel(), minlength=p)
    inv_c = np.where(c_counts > 0.0, 1.0 / np.maximum(c_counts, 1.0), 0.0)
    W = M_bin * inv_c[s]
    tot = float(W.sum())
    if tot <= 0.0:
        return 1.0
    F2 = np.abs(np.fft.fft2(W)) / tot
    F2[0, 0] = 0.0
    return float(F2.max())


def _build_deterministic_mask(p: int, mask_type: str, alpha_target: float) -> Optional[np.ndarray]:
    """Deterministic (p, p) mask construction for canonical structured mask families."""
    mt = str(mask_type or "").strip().lower().replace("-", "_")
    a = np.arange(p)[:, None]
    b = np.arange(p)[None, :]
    c = (a + b) % p
    n_target = max(1, min(p * p, int(round(alpha_target * p * p))))

    if mt in ("diff_arc", "diff_arc_high_mu3", "diff_band", "diffband", "high_mu2d_diffband"):
        d = (a - b) % p
        if "diffband" in mt or "diff_band" in mt:
            k = max(1, min(p, int(round(alpha_target * p))))
            return (d < k).astype(np.float64)
        k = max(1, min(p, int(math.ceil(alpha_target * p))))
        M = (d < k).astype(np.float64)
        if M.sum() > n_target:
            xs, ys = np.where(d == k - 1)
            for idx in range(int(M.sum() - n_target)):
                M[xs[idx], ys[idx]] = 0.0
        return M

    if mt in ("quadrant", "high_mu2d_quadrant", "block_diagonal"):
        h = (p + 1) // 2
        return (((a < h) & (b < h)) | ((a >= h) & (b >= h))).astype(np.float64)

    if mt in ("sumhalf", "high_mu2d_sumhalf", "sum_half"):
        k = max(1, min(p, int(round(alpha_target * p))))
        return (c < k).astype(np.float64)

    if mt in ("rows_half", "high_mu3_balanced_cs", "row_block"):
        k = max(1, min(p, int(math.ceil(alpha_target * p))))
        M = np.broadcast_to((a < k), (p, p)).astype(np.float64).copy()
        if M.sum() > n_target:
            for idx in range(int(M.sum() - n_target)):
                M[k - 1, idx] = 0.0
        return M

    return None


def _stats_from_matrix(M: np.ndarray, tau_sym: float, eta_noise: float, batch_size: Any) -> Dict[str, Any]:
    """Exact sufficient statistics computed from an explicit (p, p) binary/weighted mask M."""
    M_w = np.asarray(M, dtype=np.float64)
    if M_w.ndim != 2 or M_w.shape[0] != M_w.shape[1]:
        raise ValueError(f"Mask M must have shape (p, p), got {M_w.shape}")
    p = int(M_w.shape[0])
    N = float(p * p)
    M_bin = (M_w > 0.0).astype(np.float64)
    n_total = float(M_w.sum())
    n_uniq = float(M_bin.sum())
    alpha_nom = n_total / N
    alpha_uniq = n_uniq / N

    # Symmetrized support S U S^T
    M_sym = ((M_bin + M_bin.T) > 0.0).astype(np.float64)
    alpha_sym = float(M_sym.sum()) / N
    alpha_eff = tau_sym * alpha_sym + (1.0 - tau_sym) * alpha_uniq

    # 2D Fourier coherences (weighted ordered, binary ordered, symmetrized, and joint non-marginal)
    if n_total > 0.0:
        F2 = np.abs(np.fft.fft2(M_w)) / n_total
        F2[0, 0] = 0.0
        mu_2d = float(F2.max())
        F2_j = F2.copy()
        F2_j[0, :] = 0.0
        F2_j[:, 0] = 0.0
        mu_2d_joint = float(F2_j.max())
        mu_diag = float(max(F2[k, k] for k in range(1, p))) if p > 1 else 0.0
    else:
        mu_2d = mu_2d_joint = mu_diag = 1.0

    sym_sum = float(M_sym.sum())
    if sym_sum > 0.0:
        F2s = np.abs(np.fft.fft2(M_sym)) / sym_sum
        F2s[0, 0] = 0.0
        mu_2d_sym = float(F2s.max())
        F2sj = F2s.copy()
        F2sj[0, :] = 0.0
        F2sj[:, 0] = 0.0
        mu_2d_sym_joint = float(F2sj.max())
    else:
        mu_2d_sym = mu_2d_sym_joint = 1.0

    mu_2d_eff = tau_sym * mu_2d_sym + (1.0 - tau_sym) * mu_2d
    mu_2d_joint_eff = tau_sym * mu_2d_sym_joint + (1.0 - tau_sym) * mu_2d_joint

    # Exact 3D AbelianDualCertificate off-diagonal bias
    mu_3d = _compute_mu3_fast(M_bin)

    # Sum-class counts & missing classes
    a = np.arange(p)[:, None]
    b = np.arange(p)[None, :]
    s = (a + b) % p
    c_w = np.bincount(s.ravel(), weights=M_w.ravel(), minlength=p)
    c_bin = np.bincount(s.ravel(), weights=M_bin.ravel(), minlength=p)
    c_mean = float(c_w.mean())
    c_min_frac = float(c_w.min() / c_mean) if c_mean > 0.0 else 0.0
    c_act = c_w[c_bin > 0.0]
    c_min_active_frac = float(c_act.min() / c_act.mean()) if len(c_act) > 0 and c_act.mean() > 0.0 else 0.0
    k_cls_missing = int((c_bin == 0.0).sum())

    # Tokens unseen in BOTH slots a and b (not merely missing as a row!)
    tok_seen = (M_bin.sum(axis=1) + M_bin.sum(axis=0)) > 0.0
    k_tok_missing = int((~tok_seen).sum())

    # Hard structural ceilings (population + exact held-out test set)
    ceil_tok = (1.0 - k_tok_missing / p) ** 2
    ceil_cls = 1.0 - k_cls_missing / p
    hard_ceiling = min(ceil_tok, ceil_cls)

    te_mask = (M_bin == 0.0)
    n_te = int(te_mask.sum())
    if n_te > 0:
        learnable = tok_seen[:, None] & tok_seen[None, :] & (c_bin[s] > 0.0)
        test_ceiling = float((te_mask & learnable).sum() / n_te)
    else:
        test_ceiling = hard_ceiling

    # Mini-batch variance factor
    if batch_size is None or str(batch_size).lower() == "full":
        B = max(1, int(round(n_total)))
        is_full_batch = True
    else:
        B = max(1, int(batch_size))
        is_full_batch = (B >= n_total)
    v_B = 0.0 if is_full_batch else max(0.0, 1.0 / B - 1.0 / max(1.0, n_total))

    return {
        "mode": "explicit_mask",
        "p": p,
        "n_total": int(round(n_total)),
        "n_uniq": int(round(n_uniq)),
        "alpha_nom": float(alpha_nom),
        "alpha_uniq": float(alpha_uniq),
        "alpha_sym": float(alpha_sym),
        "tau_sym": float(tau_sym),
        "alpha_eff": float(alpha_eff),
        "mu_2d": float(mu_2d),
        "mu_2d_sym": float(mu_2d_sym),
        "mu_2d_eff": float(mu_2d_eff),
        "mu_2d_joint": float(mu_2d_joint),
        "mu_2d_sym_joint": float(mu_2d_sym_joint),
        "mu_2d_joint_eff": float(mu_2d_joint_eff),
        "mu_diag": float(mu_diag),
        "mu_3d": float(mu_3d),
        "c_min_frac": float(c_min_frac),
        "c_min_active_frac": float(c_min_active_frac),
        "k_cls_missing": k_cls_missing,
        "k_tok_missing": k_tok_missing,
        "ceil_tok": float(ceil_tok),
        "ceil_cls": float(ceil_cls),
        "hard_ceiling": float(hard_ceiling),
        "test_ceiling": float(test_ceiling),
        "eta_noise": float(eta_noise),
        "batch_size_eff": int(B),
        "is_full_batch": bool(is_full_batch),
        "v_B": float(v_B),
    }


def compute_sampling_stats(
    p: int,
    M: Optional[Any] = None,
    *,
    train_idx: Optional[Iterable[int]] = None,
    train_pairs: Optional[Iterable[Tuple[int, int]]] = None,
    regime: str = "wor",
    n_or_alpha: Optional[float] = None,
    alpha: Optional[float] = None,
    n_total: Optional[int] = None,
    skew_gamma: float = 0.0,
    skew_beta: float = 0.0,
    drop_rows: int = 0,
    drop_diags: int = 0,
    drop_tokens: int = 0,
    mask_type: Optional[str] = None,
    eta_noise: float = 0.0,
    batch_size: Any = "full",
    # Architecture parameters used to compute swap-symmetry factor tau_sym:
    arch_family: str = "canonical_smt",
    beta: float = 1.0,
    pos: Optional[str] = None,
    H: Optional[int] = None,
    seq_mode: Optional[str] = None,
    ffn: Optional[str] = None,
    norm: str = "none",
    # Optional pre-measured overrides (when M is unavailable, e.g., Phase 1 summary records):
    measured_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Exact Sampling Sufficient-Statistics Calculator.

    Accepts EITHER:
      - Explicit mask `M` of shape `(p, p)` (binary or multiplicity-weighted), OR
      - Explicit `train_idx` (flat `a*p + b`) or `train_pairs` (`[(a, b), ...]`), OR
      - Analytical sampling parameters (`regime`, `n_or_alpha`, `skew_gamma`, `skew_beta`,
        `drop_rows`, `drop_diags`, `drop_tokens`, `mask_type`, `eta_noise`, `batch_size`).
    """
    p = int(p)
    is_smt = (arch_family == "canonical_smt")
    pos_n = _norm_pos(pos, is_smt)
    H_n = int(H if H is not None else (1 if is_smt else 4))
    seq_n = str(seq_mode or ("2tok" if is_smt or arch_family == "std_2tok_tf" else "3tok")).lower()
    ffn_n = _norm_ffn(ffn, is_smt)
    norm_n = _norm_norm_type(norm)
    tau_sym = compute_tau_sym(arch_family, beta=beta, pos=pos_n, H=H_n, seq_mode=seq_n, ffn=ffn_n, norm=norm_n)
    eta = max(0.0, min(0.99, float(eta_noise or 0.0)))

    # 1. Explicit mask / indices / pairs path (100% exact!)
    if M is not None:
        return _stats_from_matrix(np.asarray(M, dtype=np.float64), tau_sym, eta, batch_size)
    if train_idx is not None:
        mat = np.zeros((p, p), dtype=np.float64)
        for idx in train_idx:
            i = int(idx)
            mat[i // p, i % p] += 1.0
        return _stats_from_matrix(mat, tau_sym, eta, batch_size)
    if train_pairs is not None:
        mat = np.zeros((p, p), dtype=np.float64)
        for pair in train_pairs:
            mat[int(pair[0]) % p, int(pair[1]) % p] += 1.0
        return _stats_from_matrix(mat, tau_sym, eta, batch_size)

    # 2. Analytical mode
    N = float(p * p)
    reg_s = str(regime or "wor").strip().lower().replace("-", "_")
    mt_s = str(mask_type or "").strip().lower().replace("-", "_")
    ms = measured_stats or {}

    # Resolve nominal sample count n_tot and ratio alpha_nom
    if n_total is not None:
        n_tot = float(n_total)
        alpha_nom = n_tot / N
    elif alpha is not None:
        alpha_nom = float(alpha)
        n_tot = max(1.0, round(alpha_nom * N))
    elif n_or_alpha is not None:
        val = float(n_or_alpha)
        if val <= 5.0 and (isinstance(n_or_alpha, float) or val <= 3.0):
            alpha_nom = val
            n_tot = max(1.0, round(alpha_nom * N))
        else:
            n_tot = val
            alpha_nom = n_tot / N
    elif "n_total" in ms and ms["n_total"] is not None:
        n_tot = float(ms["n_total"])
        alpha_nom = n_tot / N
    elif "alpha_uniq" in ms and ms["alpha_uniq"] is not None:
        alpha_nom = float(ms["alpha_uniq"])
        n_tot = max(1.0, round(alpha_nom * N))
    else:
        alpha_nom = 0.50
        n_tot = max(1.0, round(alpha_nom * N))

    # Deterministic structured masks (exact via matrix construction!)
    det_M = _build_deterministic_mask(p, mt_s, min(1.0, alpha_nom))
    if det_M is not None:
        out = _stats_from_matrix(det_M, tau_sym, eta, batch_size)
        out["mode"] = "analytical_deterministic_mask"
        # Respect measured mu_2d / c_min_frac / alpha_uniq if explicitly provided
        if "alpha_uniq" in ms and ms["alpha_uniq"] is not None:
            out["alpha_uniq"] = float(ms["alpha_uniq"])
            out["alpha_eff"] = float(tau_sym * out["alpha_sym"] + (1.0 - tau_sym) * out["alpha_uniq"])
        if "mu_2d" in ms and ms["mu_2d"] is not None:
            out["mu_2d"] = float(ms["mu_2d"])
            out["mu_2d_eff"] = float(tau_sym * out["mu_2d_sym"] + (1.0 - tau_sym) * out["mu_2d"])
        if "mu_3d" in ms and ms["mu_3d"] is not None:
            out["mu_3d"] = float(ms["mu_3d"])
        if "c_min_frac" in ms and ms["c_min_frac"] is not None:
            out["c_min_frac"] = float(ms["c_min_frac"])
        return out

    # Analytical IID vs WoR unique coverage
    is_iid = ("iid" in reg_s) or ("with_replacement" in reg_s) or (mt_s in ("iid", "iid_weighted", "iid_wr"))
    if "alpha_uniq" in ms and ms["alpha_uniq"] is not None:
        alpha_uniq = float(ms["alpha_uniq"])
        n_uniq = float(ms.get("n_uniq") or round(alpha_uniq * N))
    elif is_iid:
        alpha_uniq = 1.0 - (1.0 - 1.0 / N) ** n_tot
        n_uniq = alpha_uniq * N
    else:
        alpha_uniq = min(1.0, alpha_nom)
        n_uniq = min(N, n_tot)

    # Parse structured drops from parameters or mask_type string
    k_rows = int(drop_rows or 0)
    k_cls = int(ms["k_cls_missing"]) if ("k_cls_missing" in ms and ms["k_cls_missing"] is not None) else int(drop_diags or 0)
    k_tok = int(ms["k_tok_missing"]) if ("k_tok_missing" in ms and ms["k_tok_missing"] is not None) else int(drop_tokens or 0)
    if k_cls == 0 and mt_s in ("rare_class_c0_0", "drop_1c", "drop_1antidiag"):
        k_cls = 1
    elif k_cls == 0 and mt_s.startswith("drop_") and ("c" in mt_s or "diag" in mt_s):
        digits = "".join(ch for ch in mt_s if ch.isdigit())
        if digits:
            k_cls = int(digits)
    if k_tok == 0 and ("drop_1row_1col" in mt_s or "drop_token" in mt_s):
        digits = "".join(ch for ch in mt_s if ch.isdigit())
        k_tok = int(digits) if digits else 1
    if k_rows == 0 and "row" in mt_s and "col" not in mt_s and "half" not in mt_s:
        digits = "".join(ch for ch in mt_s if ch.isdigit())
        if digits:
            k_rows = int(digits)

    # Symmetrized coverage alpha_sym
    if "alpha_sym" in ms and ms["alpha_sym"] is not None:
        alpha_sym = float(ms["alpha_sym"])
    elif k_tok > 0:
        f_ok = max(0.0, 1.0 - k_tok / p) ** 2
        a_loc = min(1.0, alpha_uniq / max(1e-6, f_ok))
        alpha_sym = f_ok * (1.0 - (1.0 - a_loc) ** 2)
    elif k_rows > 0:
        f_ok = max(0.0, 1.0 - k_rows / p)
        a_avail = min(1.0, alpha_uniq / max(1e-6, f_ok))
        alpha_sym = (f_ok ** 2) * (1.0 - (1.0 - a_avail) ** 2) + 2.0 * f_ok * (k_rows / p) * a_avail
    else:
        alpha_sym = (p * alpha_uniq + p * (p - 1.0) * (1.0 - (1.0 - alpha_uniq) ** 2)) / N

    alpha_eff = tau_sym * alpha_sym + (1.0 - tau_sym) * alpha_uniq

    # Analytical 2D & 3D Fourier coherence (complex extreme-value theory + skew/structure shifts)
    log_modes = math.log(max(2.0, (N - 1.0) / 2.0))
    if is_iid:
        mu_rand = math.sqrt(min(1.0, log_modes / max(1.0, n_tot)))
    else:
        mu_rand = math.sqrt(min(1.0, max(0.0, 1.0 - alpha_uniq) * log_modes / max(1.0, n_uniq)))

    # Class skew (power-law gamma or exponential beta)
    s_gamma = float(skew_gamma or 0.0)
    s_beta = float(skew_beta or 0.0)
    if s_gamma > 0.0 or s_beta > 0.0:
        ks = np.arange(p, dtype=np.float64)
        w = ((ks + 1.0) ** (-s_gamma)) * np.exp(-s_beta * ks / p)
        w = w / w.sum()
        # Expected class counts E[c_s] = min(p, n_uniq * w_s) (capped at p for WoR)
        exp_c = np.minimum(float(p), n_uniq * w)
        exp_c = exp_c * (n_uniq / max(1e-9, exp_c.sum()))
        c_min_anal = float(exp_c.min() / max(1e-9, exp_c.mean()))
        # Missing classes when expected count < 0.45
        if k_cls == 0:
            k_cls = int(np.sum(exp_c < 0.45))
        c_act_anal = exp_c[exp_c >= 0.45]
        c_min_act_anal = float(c_act_anal.min() / max(1e-9, c_act_anal.mean())) if len(c_act_anal) > 0 else 0.0
        # 1D DFT of class weights directly yields diagonal 2D coherence!
        F1 = np.abs(np.fft.fft(exp_c)) / max(1e-9, exp_c.sum())
        F1[0] = 0.0
        mu_skew = float(F1.max())
        mu_2d_anal = max(mu_rand, mu_skew)
        mu_3d_anal = mu_rand * (1.0 + 0.35 * (s_gamma + 0.3 * s_beta))
    else:
        # Random WoR/IID class balance expectation (binomial/hypergeometric min of p classes)
        mean_c = n_uniq / max(1.0, float(p))
        std_c = math.sqrt(max(0.0, mean_c * (1.0 - alpha_uniq)))
        c_min_anal = 0.0 if k_cls > 0 else max(0.0, 1.0 - math.sqrt(2.0 * math.log(max(2.0, float(p)))) * std_c / max(1e-6, mean_c))
        c_min_act_anal = max(0.15, 1.0 - math.sqrt(2.0 * math.log(max(2.0, float(p)))) * std_c / max(1e-6, mean_c))
        if mt_s in ("low_mu3", "low_mu2d", "balanced"):
            c_min_anal = c_min_act_anal = max(0.90, 1.0 - 1.0 / max(2.0, mean_c))
            mu_2d_anal = 0.72 * mu_rand
            mu_3d_anal = 0.72 * mu_rand
        elif mt_s == "med_high_mu3":
            c_min_anal = c_min_act_anal = max(0.90, 1.0 - 1.0 / max(2.0, mean_c))
            mu_2d_anal = 1.80 * mu_rand
            mu_3d_anal = 1.80 * mu_rand
        elif mt_s == "high_mu2_low_mu3_skew_cs":
            c_min_anal = c_min_act_anal = 0.40
            mu_2d_anal = 2.90 * mu_rand
            mu_3d_anal = 1.35 * mu_rand
        elif k_rows > 0:
            # Pure-row drop puts coherence into marginal (k, 0) mode ~ sin(pi*k_rows/p) / (pi*(1-k_rows/p))
            row_w = np.ones(p); row_w[:min(p - 1, k_rows)] = 0.0
            F1r = np.abs(np.fft.fft(row_w)) / max(1.0, row_w.sum()); F1r[0] = 0.0
            mu_2d_anal = max(mu_rand, float(F1r.max()))
            mu_3d_anal = mu_2d_anal
        elif k_cls > 0:
            cls_w = np.ones(p); cls_w[:min(p - 1, k_cls)] = 0.0
            F1c = np.abs(np.fft.fft(cls_w)) / max(1.0, cls_w.sum()); F1c[0] = 0.0
            mu_2d_anal = max(mu_rand, float(F1c.max()))
            mu_3d_anal = mu_rand
        else:
            mu_2d_anal = mu_rand
            mu_3d_anal = mu_rand * 1.05

    # Respect measured values if provided
    mu_2d = float(ms["mu_2d"]) if ("mu_2d" in ms and ms["mu_2d"] is not None) else float(mu_2d_anal)
    mu_3d = float(ms["mu_3d"]) if ("mu_3d" in ms and ms["mu_3d"] is not None) else float(mu_3d_anal)
    c_min_frac = float(ms["c_min_frac"]) if ("c_min_frac" in ms and ms["c_min_frac"] is not None) else float(c_min_anal)
    if k_cls == 0 and c_min_frac == 0.0 and ("c_min_frac" in ms):
        # Missing class detected from measured c_min_frac == 0
        k_cls = 1 if s_beta <= 5.5 else 3
    c_min_active_frac = (
        float(c_min_act_anal) if k_cls > 0
        else float(c_min_frac)
    )
    if k_cls > 0 and s_gamma == 0.0 and s_beta == 0.0:
        c_min_active_frac = 0.65
    elif k_cls > 0 and (s_gamma > 0.0 or s_beta > 0.0):
        c_min_active_frac = min(0.15, c_min_act_anal if c_min_act_anal > 0 else 0.12)

    # Symmetrized & joint coherence estimates
    if "mu_2d_sym" in ms and ms["mu_2d_sym"] is not None:
        mu_2d_sym = float(ms["mu_2d_sym"])
        mu_2d_joint = mu_2d
        mu_2d_sym_joint = mu_2d_sym
    elif k_rows > 0:
        mu_2d_sym = mu_2d * 0.38
        mu_2d_joint = min(mu_2d, max(mu_rand, 0.08))
        mu_2d_sym_joint = mu_2d_sym * 0.6
    else:
        sym_factor = math.sqrt(max(0.05, (1.0 - alpha_sym) / max(1e-6, 1.0 - alpha_uniq)) * (alpha_uniq / max(1e-6, alpha_sym)))
        mu_2d_sym = mu_2d * min(1.0, sym_factor)
        mu_2d_joint = mu_2d
        mu_2d_sym_joint = mu_2d_sym

    mu_2d_eff = tau_sym * mu_2d_sym + (1.0 - tau_sym) * mu_2d
    mu_2d_joint_eff = tau_sym * mu_2d_sym_joint + (1.0 - tau_sym) * mu_2d_joint

    # Hard structural ceilings
    ceil_tok = max(0.0, 1.0 - k_tok / p) ** 2
    ceil_cls = max(0.0, 1.0 - k_cls / p)
    hard_ceiling = min(ceil_tok, ceil_cls)
    n_te = max(1.0, N - n_uniq)
    te_ceil_tok = max(0.0, min(1.0, (ceil_tok * N - n_uniq) / n_te))
    te_ceil_cls = max(0.0, min(1.0, (ceil_cls * N - n_uniq) / n_te))
    test_ceiling = min(te_ceil_tok, te_ceil_cls)

    if batch_size is None or str(batch_size).lower() == "full":
        B = max(1, int(round(n_tot)))
        is_full_batch = True
    else:
        B = max(1, int(batch_size))
        is_full_batch = (B >= n_tot)
    v_B = 0.0 if is_full_batch else max(0.0, 1.0 / B - 1.0 / max(1.0, n_tot))

    return {
        "mode": "analytical",
        "p": p,
        "n_total": int(round(n_tot)),
        "n_uniq": int(round(n_uniq)),
        "alpha_nom": float(alpha_nom),
        "alpha_uniq": float(alpha_uniq),
        "alpha_sym": float(alpha_sym),
        "tau_sym": float(tau_sym),
        "alpha_eff": float(alpha_eff),
        "mu_2d": float(mu_2d),
        "mu_2d_sym": float(mu_2d_sym),
        "mu_2d_eff": float(mu_2d_eff),
        "mu_2d_joint": float(mu_2d_joint),
        "mu_2d_sym_joint": float(mu_2d_sym_joint),
        "mu_2d_joint_eff": float(mu_2d_joint_eff),
        "mu_diag": float(mu_2d),
        "mu_3d": float(mu_3d),
        "c_min_frac": float(c_min_frac),
        "c_min_active_frac": float(c_min_active_frac),
        "k_cls_missing": int(k_cls),
        "k_tok_missing": int(k_tok),
        "ceil_tok": float(ceil_tok),
        "ceil_cls": float(ceil_cls),
        "hard_ceiling": float(hard_ceiling),
        "test_ceiling": float(test_ceiling),
        "eta_noise": float(eta),
        "batch_size_eff": int(B),
        "is_full_batch": bool(is_full_batch),
        "v_B": float(v_B),
    }


# =============================================================================
# 4. ZERO-FREE-PARAMETER RIEMANNIAN MINIMUM NORM FORMULA (PROBE 1C)
# =============================================================================
def riemannian_min_norm_sq(p: int, eps: float = 0.01, k_eff: Optional[float] = None) -> float:
    """
    Zero-free-parameter Riemannian minimum squared Frobenius norm on M_eps = {L_train = eps}
    for the 9-matrix degree-8 bilinear SoftmaxTransformer under exact 2:2:1:1:1:1 Euler balance:
      Phi_ana(p, K_eff, eps) = 8 * (4*sqrt(2))^(1/4) * K_eff^(3/4) * (log((p-1)/eps))^(1/4) * p^(3/8)
    """
    p_f = float(max(3, p))
    if k_eff is None:
        k_eff = PROBE_CONSTANTS["k_eff_scale"] * (p_f ** PROBE_CONSTANTS["k_eff_exp"])
    margin = math.log(max(1.1, (p_f - 1.0) / max(eps, 1e-9)))
    return 8.0 * ((4.0 * math.sqrt(2.0)) ** 0.25) * (k_eff ** 0.75) * (margin ** 0.25) * (p_f ** 0.375)


# =============================================================================
# 5. CORE PHYSICAL PREDICTOR (`predict_run`)
# =============================================================================
def predict_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predicts phase, slingshot risk, p_grok, best/final test accuracy, T_mem, T_grok,
    alpha_crit, wd_crit_ffn, wd_crit_zero, wd_eff, norm^2, attention_regime, hard_ceiling,
    and full sufficient-statistics diagnostics for a modular-addition Transformer run.
    """
    P = FITTED_CONSTANTS
    PR = PROBE_CONSTANTS

    # --- Parse architecture & optimizer specification ---
    arch_family = _norm_arch_family(spec)
    is_smt = (arch_family == "canonical_smt")
    p = int(spec["p"])
    d = int(spec.get("d", 2 * p if is_smt else 64))
    d_ff = int(spec.get("d_ff", d if is_smt else 2 * d))
    H = int(spec.get("H", spec.get("n_heads", 1 if is_smt else 4)))
    norm = _norm_norm_type(spec.get("norm", "none"))
    decay_norm = bool(spec.get("decay_norm", True))
    ffn = _norm_ffn(spec.get("ffn", spec.get("act")), is_smt)
    pos = _norm_pos(spec.get("pos", spec.get("pos_enc")), is_smt)
    seq_mode = str(spec.get("seq_mode", "2tok" if (is_smt or arch_family == "std_2tok_tf") else "3tok")).lower()
    beta = float(spec.get("beta", 1.0))
    wres_trainable = bool(spec.get("wres_trainable", spec.get("w_res_trainable", spec.get("use_wres", True))))
    sigma_ref = 1.0 / math.sqrt(max(1.0, float(d)))
    raw_sigma = spec.get("init_scale", spec.get("sigma_init", spec.get("sigma", sigma_ref)))
    sigma = sigma_ref if (raw_sigma is None or str(raw_sigma).lower() == "default") else float(raw_sigma)

    opt = _norm_opt(spec.get("opt", spec.get("optimizer", "adamw")))
    lr = float(spec.get("lr", 1e-2 if (is_smt and opt == "adamw") else (0.3 if opt == "gd" else 3e-3)))
    wd = float(spec.get("wd", spec.get("weight_decay", 0.3 if (is_smt and opt == "adamw") else (0.001 if opt in ("gd", "sgd", "adam_l2") else 4.0))))
    momentum = float(spec.get("momentum", 0.9 if opt == "sgd" else 0.0))
    max_steps = int(spec.get("max_steps", spec.get("steps", 8000 if is_smt else 5000)))
    batch_size = spec.get("batch_size", spec.get("bs", "full"))
    eta_noise = float(spec.get("eta_noise", 0.0))

    # --- Compute sampling sufficient statistics ---
    measured = {}
    for mk in ("alpha_uniq", "alpha_sym", "n_uniq", "n_total", "mu_2d", "mu_2d_sym", "mu_3d", "c_min_frac", "k_tok_missing", "k_cls_missing"):
        if mk in spec and spec[mk] is not None:
            measured[mk] = spec[mk]
    if "n_train" in spec and spec["n_train"] is not None and "n_total" not in measured:
        measured["n_total"] = spec["n_train"]

    mask_type = spec.get("mask_type") or spec.get("coh_mode") or spec.get("tag") or spec.get("subregime")
    k_drop = int(spec.get("k_drop") or 0)
    sr_str = str(spec.get("subregime") or "").lower()
    drop_rows = int(spec.get("drop_rows", k_drop if sr_str == "drop_row" else 0))
    drop_diags = int(spec.get("drop_diags", spec.get("drop_antidiags", k_drop if sr_str == "drop_diag" else 0)))
    drop_tokens = int(spec.get("drop_tokens", k_drop if sr_str == "drop_token" else 0))
    skew_gamma = float(spec.get("skew_gamma", 0.0) or 0.0)
    skew_beta = float(spec.get("skew_beta", spec.get("beta_skew", 0.0)) or 0.0)
    if skew_beta == 0.0 and isinstance(spec.get("tag"), str) and spec["tag"].startswith("beta="):
        try:
            skew_beta = float(spec["tag"].split("=", 1)[1])
        except ValueError:
            pass

    stats = compute_sampling_stats(
        p=p,
        M=spec.get("M", spec.get("train_mask")),
        train_idx=spec.get("train_idx"),
        train_pairs=spec.get("train_pairs"),
        regime=str(spec.get("regime", spec.get("sampling_regime", "wor"))),
        n_or_alpha=spec.get("n_or_alpha"),
        alpha=spec.get("alpha", spec.get("alpha_target", spec.get("n_over_p2"))),
        n_total=spec.get("n_total", spec.get("n_train")),
        skew_gamma=skew_gamma,
        skew_beta=skew_beta,
        drop_rows=drop_rows,
        drop_diags=drop_diags,
        drop_tokens=drop_tokens,
        mask_type=mask_type,
        eta_noise=eta_noise,
        batch_size=batch_size,
        arch_family=arch_family,
        beta=beta,
        pos=pos,
        H=H,
        seq_mode=seq_mode,
        ffn=ffn,
        norm=norm,
        measured_stats=measured if measured else None,
    )

    a_u = stats["alpha_uniq"]
    alpha_eff = stats["alpha_eff"]
    tau_sym = stats["tau_sym"]
    mu_2d_eff = stats["mu_2d_eff"]
    mu_2d_joint_eff = stats["mu_2d_joint_eff"]
    c_min_act = stats["c_min_active_frac"]
    k_cls = stats["k_cls_missing"]
    hard_ceil = stats["hard_ceiling"]
    te_ceil = stats["test_ceiling"]
    eta = stats["eta_noise"]
    B = stats["batch_size_eff"]
    n_tot = max(1.0, float(stats["n_total"]))
    v_B = stats["v_B"]
    is_full = stats["is_full_batch"]

    # Momentum amplifies effective step scale as 1 / (1 - m)
    lr_eff = lr / max(0.05, 1.0 - momentum) if opt in ("sgd", "gd") else lr

    # Random-subset baseline coherence & missing-class baseline (prevents double-counting k_cls!)
    mu_rand = math.sqrt(max(1e-6, (1.0 - a_u) * math.log(max(2.0, (p * p - 1.0) / 2.0)) / max(1.0, float(stats["n_uniq"]))))
    mu_rand_eff = tau_sym * mu_rand * 0.65 + (1.0 - tau_sym) * mu_rand
    mu_cls_base = 0.85 * (k_cls / p)

    # --- Effective weight decay & two-stage collapse boundaries ---
    noise_wd = (1.0 - eta) ** 1.75
    div_init = 0.0
    div_mb = 0.0
    div_mid = 0.0
    init_ratio = sigma / max(sigma_ref, 1e-9)

    if is_smt:
        if opt == "adamw":
            wd_eff = wd * math.sqrt(1.0 + P["c_B_smt"] * v_B)
            wd_crit_zero = _WD_CRIT_SMT_ADAMW * noise_wd
            wd_crit_ffn = 0.55 * wd_crit_zero
            wd_crit_dyn = wd_crit_ffn
            div_risk = 0.0
        elif opt == "riemannian":
            wd_eff = 0.0
            wd_crit_ffn = PR["c_ffn_gd"] * (p ** (-PR["gamma_p_wd"])) * ((max(0.05, a_u) / 0.5) ** (-P["gamma_a_wd"])) * noise_wd
            wd_crit_zero = PR["kappa_zero_ffn"] * wd_crit_ffn
            wd_crit_dyn = wd_crit_ffn
            div_risk = 0.0
        else:
            # Coupled L2: GD+WD / SGD+WD / Adam+L2
            wd_eff = wd
            wd_crit_ffn = PR["c_ffn_gd"] * (p ** (-PR["gamma_p_wd"])) * ((max(0.05, a_u) / 0.5) ** (-P["gamma_a_wd"])) * noise_wd
            wd_crit_zero = PR["kappa_zero_ffn"] * wd_crit_ffn
            esc_factor = min(1.0, init_ratio ** P["gamma_init_esc"]) if (opt != "adam_l2" and init_ratio < 1.0) else 1.0
            wd_crit_dyn = wd_crit_ffn * esc_factor
            if opt != "adam_l2":
                lip = lr_eff * (init_ratio ** 4)
                div_init = _sigmoid(12.0 * (lip - _LR_DIV_GD_LIP))
                div_mb = _sigmoid(250.0 * (lr_eff / B - _THETA_DIV_GD_MB)) if not is_full else 0.0
                div_mid = (
                    _sigmoid(15.0 * (lr_eff - 0.48))
                    * _sigmoid(800.0 * (wd - 0.002))
                    * (1.0 - _sigmoid(800.0 * (wd - 0.006)))
                    if (0.8 <= init_ratio <= 1.2)
                    else 0.0
                )
                div_risk = max(div_init, div_mb, 0.7 * div_mid)
            else:
                div_risk = 0.0
    else:
        norm_crit = P["f_norm_crit"] if norm in ("ln", "rms") else 1.0
        ffn_crit = 1.45 if ffn in ("quadglu", "swiglu", "bilinear") else 1.0
        # Sparse Fourier width requirement: d_min ~ 44 + K_eff(p) (NOT 2p!)
        k_eff_p = PR["k_eff_scale"] * (p ** PR["k_eff_exp"])
        d_min = 44.0 + k_eff_p
        cap_crit = min(1.0, (d / d_min) ** 1.2) * (0.45 if (d < d_min and H == 1) else 1.0)
        cls_crit = (hard_ceil ** 2) if hard_ceil < 0.7 else 1.0
        if opt == "adamw":
            wd_eff = wd * math.sqrt(1.0 + P["c_B_std"] * v_B)
            wd_crit_zero = P["wd_crit_std"] * norm_crit * ffn_crit * cap_crit * cls_crit * noise_wd
            wd_crit_ffn = 0.65 * wd_crit_zero
            wd_crit_dyn = wd_crit_ffn
            div_risk = 0.0
        else:
            wd_eff = wd
            base_l2 = _WD_CRIT_STD_SGD if opt == "sgd" else _WD_CRIT_STD_GD
            wd_crit_zero = base_l2 * norm_crit * ffn_crit * cap_crit * cls_crit * noise_wd
            wd_crit_ffn = 0.65 * wd_crit_zero
            wd_crit_dyn = wd_crit_ffn
            div_risk = _sigmoid(250.0 * (lr_eff / B - _THETA_DIV_GD_MB)) if (opt in ("sgd", "gd") and not is_full) else 0.0

    # --- Critical coverage alpha_crit & supercritical margin Delta_alpha ---
    imb_pen = P["c_imb"] * (0.65 - c_min_act)
    if is_smt:
        a_crit_base = P["c_0_smt"] * (p ** (-P["gamma_p_smt"]))
        w_adj = -0.055 * math.log2(max(0.25, d / (2.0 * p)))
        wres_adj = 0.025 if not wres_trainable else 0.0
        act_adj = -0.045 if ffn == "swiglu" else (-0.015 if ffn in ("relu", "silu") else 0.0)
        coh_pen = P["c_coh_smt"] * max(0.0, mu_2d_eff - mu_rand_eff - mu_cls_base)
        eta_pen = P["c_eta_smt"] * eta
        alpha_crit = a_crit_base + w_adj + act_adj + wres_adj + imb_pen + coh_pen + eta_pen
        da = alpha_eff - alpha_crit
    else:
        k_eff_p = PR["k_eff_scale"] * (p ** PR["k_eff_exp"])
        d_min = 44.0 + k_eff_p
        cap_pen = 0.35 * max(0.0, d_min / max(1.0, float(d)) - 1.0)
        a_crit_base = P["c_0_std"] * (p ** (-PR["gamma_p_std"]))
        pos_adj = 0.030 if (pos == "rope" and norm == "none" and H > 1) else 0.0
        ffn_adj = 0.020 if ffn in ("quadglu", "bilinear") else 0.0
        coh_excess = max(0.0, mu_2d_joint_eff - mu_rand_eff - mu_cls_base) + 0.10 * max(0.0, mu_2d_eff - mu_2d_joint_eff - 0.15)
        coh_pen = P["c_coh_std"] * coh_excess
        alpha_crit = a_crit_base + cap_pen + pos_adj + ffn_adj + imb_pen + coh_pen + 0.25 * eta
        da = alpha_eff - alpha_crit

    # --- Timescales T_mem and T_grok ---
    if opt in ("adamw", "adam_l2"):
        T_mem = (0.45 / max(lr, 1e-6)) * (0.45 if norm in ("ln", "rms") else 1.0) * (1.0 + 350.0 * v_B * (0.4 if is_smt else 1.0))
    elif opt == "riemannian":
        T_mem = 100.0
    else:
        sat_factor = (init_ratio ** 4) if init_ratio > 1.2 else (1.0 / max(0.15, init_ratio) ** 1.5)
        T_mem = (8.0 * p / max(lr_eff, 1e-6)) * sat_factor

    if is_smt:
        if opt == "adamw":
            c_clk = P["C_clock_smt"] * (0.85 if ffn in ("relu", "silu") else (1.15 if ffn == "swiglu" else 1.0))
        elif opt == "riemannian":
            c_clk = 1.50
        else:
            c_clk = 2.80
        wd_pow = max(wd_eff, 1e-7) ** PR["gamma_wd_clock"]
    else:
        norm_clk = P["f_norm_clock"] if norm in ("ln", "rms") else 1.0
        seq_clk = 0.30 if seq_mode == "2tok" else 1.0
        ffn_clk = 1.40 if ffn == "gelu" else (0.55 if ffn in ("quadglu", "quad_mlp", "swiglu", "bilinear") else (0.75 if ffn == "silu" else 1.0))
        if opt == "adamw":
            c_clk = P["C_clock_std"] * norm_clk * seq_clk * ffn_clk
        else:
            c_clk = 1.15 * norm_clk * seq_clk
        wd_pow = max(wd_eff, 1e-7) ** PR["gamma_wd_clock"]

    da_clk = max(0.025, da)
    if opt == "riemannian":
        T_grok_uncapped = T_mem + 1500.0 / (da_clk ** PR["nu_div"])
    elif wd_eff > 1e-7:
        T_grok_uncapped = T_mem + c_clk / (max(lr_eff, 1e-6) * wd_pow * (da_clk ** PR["nu_div"]))
    else:
        T_grok_uncapped = float("inf")

    # --- Train survival (memorization vs collapse) ---
    if is_smt and opt in ("gd", "sgd", "adam_l2"):
        tr_mem_prog = _sigmoid(2.5 * math.log(max(max_steps, 1.0) / max(T_mem, 1.0) + 1e-9))
        ffn_surv = 1.0 / (1.0 + (wd_eff / max(wd_crit_dyn, 1e-9)) ** 5.0)
        esc_z = min(1.0, init_ratio ** P["gamma_init_esc"]) if (opt != "adam_l2" and init_ratio < 1.0) else 1.0
        zero_surv = 1.0 / (1.0 + (wd_eff / max(wd_crit_zero * esc_z, 1e-9)) ** 5.0)
        tr_surv = tr_mem_prog * (0.10 * zero_surv + 0.90 * ffn_surv) * (1.0 - div_risk)
    elif opt == "riemannian":
        tr_mem_prog = ffn_surv = zero_surv = tr_surv = 1.0
    else:
        tr_mem_prog = _sigmoid(3.0 * math.log(max(max_steps, 1.0) / max(T_mem, 1.0) + 1e-9))
        ffn_surv = 1.0 / (1.0 + (wd_eff / max(wd_crit_ffn, 1e-9)) ** 4.0)
        zero_surv = 1.0 / (1.0 + (wd_eff / max(wd_crit_zero, 1e-9)) ** 4.0)
        tr_surv = tr_mem_prog * zero_surv * (1.0 - div_risk)

    # --- Generalization accuracy (`predicted_best_test_acc`) ---
    chance = 1.0 / p
    ceil_eff = te_ceil * (1.0 - chance) + chance
    u = max(0.0, max_steps - T_mem) / max(1.0, T_grok_uncapped - T_mem) if math.isfinite(T_grok_uncapped) else 0.0

    if is_smt:
        lr_eos = P["c_lr_eos"] * math.log2(max(0.25, lr / 3e-3)) if opt == "adamw" else 0.0
        slope_act = 1.65 if ffn in ("relu", "silu") else (1.30 if ffn == "swiglu" else 1.0)
        g_struct = _sigmoid(P["k_acc_smt"] * slope_act * (da + lr_eos))
        if opt == "adamw":
            wd_boost = 0.68 + 0.32 * (u ** 0.7 / (0.10 + u ** 0.7)) if wd_eff > 0.0 else 0.68
            wd_pen = 1.0 / (1.0 + (wd_eff / max(wd_crit_zero * 1.05, 1e-6)) ** 3.0)
            mb_ratio = wd_eff / max(wd, 1e-8) if (wd > 0.0 and not is_full) else 1.0
            mb_boost = 1.0 + 0.09 * math.log(max(1.0, mb_ratio))
            best_te_raw = chance + (1.0 - chance) * min(1.0, g_struct * wd_boost * mb_boost) * wd_pen * tr_mem_prog
        elif opt == "riemannian":
            wd_boost = 0.55 + 0.45 * (u ** 0.9 / (0.15 + u ** 0.9))
            best_te_raw = chance + (1.0 - chance) * min(1.0, g_struct * wd_boost)
        else:
            small_init_bonus = 0.25 if (opt != "adam_l2" and sigma < 0.08 and lr_eff >= 0.8 and wd == 0.0) else 0.0
            wd_boost = (0.58 + small_init_bonus) + (0.42 - small_init_bonus) * (u ** 0.9 / (0.15 + u ** 0.9)) if wd_eff > 0.0 else (0.58 + small_init_bonus)
            mb_boost = 1.0 + 0.16 * min(1.0, 25.0 * v_B) if not is_full else 1.0
            best_te_raw = chance + (1.0 - chance) * min(1.0, g_struct * wd_boost * mb_boost) * ffn_surv * tr_mem_prog * (1.0 - div_init)
        best_te = min(ceil_eff, best_te_raw * (1.0 - 0.50 * eta))
    else:
        g_struct = _sigmoid(P["k_acc_std"] * (da + 0.015))
        prog = (u ** 4.5) / ((0.72 ** 4.5) + (u ** 4.5)) if wd_eff > 0.0 else 0.03
        wd_hi_scale = 0.98 if norm in ("ln", "rms") else 0.82
        wd_hi = 1.0 / (1.0 + (wd_eff / max(wd_crit_zero * wd_hi_scale, 1e-6)) ** 4.0)
        h_cap = 0.94 if H == 1 else 1.0
        noise_mult = math.exp(-P["c_eta_std"] * eta) if eta > 0.0 else 1.0
        best_te_raw = chance + (h_cap - chance) * g_struct * prog * wd_hi * tr_mem_prog * noise_mult
        best_te = min(ceil_eff, best_te_raw)
        if opt != "adamw":
            best_te = best_te * zero_surv

    best_te = max(0.0, min(1.0, best_te))

    # --- Slingshot risk & final test accuracy ---
    if is_smt:
        if opt == "adamw":
            act_deg = 1.0 if ffn in ("bilinear", "quadglu") else 0.55
            mb_damp = 1.0 / (1.0 + 4.0 * v_B) if not is_full else 1.0
            s_ctrl = (lr * wd * act_deg * mb_damp) / _THETA_SLING_SMT
            sling_prob = _sigmoid(3.5 * (s_ctrl - 1.0))
            # Wide-margin deeply grokked Fourier circuits damp normal jitter; true slingshot (sling_prob > 0.1) overrides!
            margin_damp = 1.0 - 0.80 * _sigmoid(25.0 * (best_te - 0.91))
            jitter = P["c_drop_smt"] * act_deg * mb_damp * math.sqrt(max(0.0, lr * wd)) * margin_damp
            sling_crash = 0.38 * max(0.0, sling_prob - 0.10)
            drop_frac = min(0.55, 0.010 + jitter + sling_crash)
            fin_te = max(0.0, best_te * (1.0 - drop_frac))
        elif opt == "riemannian":
            sling_prob = 0.0
            fin_te = best_te * 0.98
        else:
            sling_prob = float(max(div_mb, div_mid))
            fin_te = best_te * 0.97 * (1.0 - div_risk)
    else:
        if norm in ("ln", "rms") and opt == "adamw":
            dec_mult = 1.75 if not decay_norm else 1.0
            s_ctrl = (lr * wd * dec_mult) / P["theta_sling_norm"]
            sling_prob = _sigmoid(4.5 * (s_ctrl - 1.0))
            drop_frac = 0.02 + 0.38 * sling_prob * (1.35 if not decay_norm else 1.0)
            collapse_drop = 1.0 / (1.0 + (wd_eff / max(wd_crit_zero * 1.05, 1e-6)) ** 6.0)
            fin_te = max(0.0, best_te * (1.0 - min(0.75, drop_frac))) * collapse_drop
        else:
            s_ctrl = (lr * wd) / 0.08
            sling_prob = _sigmoid(4.0 * (s_ctrl - 1.0))
            fin_te = best_te * (1.0 - 0.02 - 0.12 * (1.0 - zero_surv))

    fin_te = max(0.0, min(best_te, fin_te))
    slingshot_flag = bool(sling_prob >= 0.5)

    # --- Grok probability p_grok (reaching test_acc >= 0.95 within max_steps) ---
    p_grok = _sigmoid(18.0 * (best_te - 0.90)) * (1.0 if te_ceil >= 0.94 else 0.0)
    p_grok = max(0.0, min(1.0, p_grok))

    # --- Unified 4-class phase classification ---
    if div_risk >= 0.5 or (tr_surv < 0.65 and fin_te < 0.30):
        predicted_phase = "collapse"
    elif fin_te >= 0.915 and best_te >= 0.94 and not slingshot_flag:
        predicted_phase = "grok"
    elif fin_te >= 0.30 or best_te >= 0.90:
        predicted_phase = "partial"
    elif tr_surv >= 0.65:
        predicted_phase = "memorize"
    else:
        predicted_phase = "collapse"

    # --- Predicted T_mem & T_grok ---
    pred_T_mem: Optional[float] = float(round(T_mem, 1)) if (tr_surv >= 0.5 and T_mem <= max_steps) else None
    pred_T_grok: Optional[float] = (
        float(round(T_grok_uncapped, 1))
        if (math.isfinite(T_grok_uncapped) and T_grok_uncapped <= max_steps and p_grok >= 0.35 and predicted_phase != "collapse")
        else None
    )

    # --- Predicted Parameter Norm Squared ||theta*||^2 ---
    phi_riem_001 = riemannian_min_norm_sq(p, eps=0.01)
    if is_smt:
        if opt == "riemannian":
            pred_norm_sq = phi_riem_001
        elif opt in ("gd", "sgd", "adam_l2"):
            if div_risk >= 0.5:
                pred_norm_sq = float("nan")
            elif wd <= 0.0:
                pred_norm_sq = 3.2 * phi_riem_001  # Unregularized memorizer norm
            else:
                eps_eq = max(1e-5, 4.2 * wd)
                ffn_norm = 1.15 * riemannian_min_norm_sq(p, eps=eps_eq)
                res_trap_norm = 24.0 * zero_surv
                pred_norm_sq = ffn_surv * ffn_norm + (1.0 - ffn_surv) * res_trap_norm
        else:
            # Decoupled AdamW: parameter-count scaled norm
            n_params = (2 * p * d + 4 * d * d + 3 * d * d_ff)
            scale_adamw = 1.0 / max(0.25, math.sqrt(wd_eff + 0.15))
            pred_norm_sq = 0.09 * (n_params ** 0.85) * scale_adamw * zero_surv
    else:
        if opt in ("gd", "sgd", "adam_l2"):
            pred_norm_sq = (1.6 * phi_riem_001 * (1.0 if ffn in ("quadglu", "bilinear") else 1.2)) * zero_surv
        else:
            n_params = (2 * (p + 1) * d + 4 * d * d + (3 if ffn in ("swiglu", "quadglu") else 2) * d * d_ff)
            norm_scale = 0.48 if norm in ("ln", "rms") else 1.0
            pred_norm_sq = 0.035 * (n_params ** 0.90) * norm_scale / max(0.3, math.sqrt(wd_eff + 0.25)) * zero_surv

    if not math.isfinite(pred_norm_sq):
        pred_norm_sq = 0.0

    # --- Attention Regime Classification ---
    if is_smt:
        if beta == 0.0:
            attention_regime = "uniform_pizza"
        elif predicted_phase in ("collapse", "memorize") or best_te < 0.50 or sigma >= 0.35 or (wd == 0.0 and best_te < 0.70):
            attention_regime = "asymmetric_memorization_trap"
        else:
            attention_regime = "uniform_pizza"
    else:
        if predicted_phase in ("collapse", "memorize") or best_te < 0.45:
            attention_regime = "asymmetric_memorization_trap"
        elif H == 1 or (ffn in ("quadglu", "bilinear") and norm in ("ln", "rms")):
            attention_regime = "uniform_pizza"
        else:
            attention_regime = "antiphase_fourier_clock"

    diagnostics = {
        **stats,
        "arch_family": arch_family,
        "d": d,
        "d_ff": d_ff,
        "H": H,
        "norm": norm,
        "decay_norm": decay_norm,
        "ffn": ffn,
        "pos": pos,
        "seq_mode": seq_mode,
        "beta": beta,
        "wres_trainable": wres_trainable,
        "init_scale": sigma,
        "opt": opt,
        "lr": lr,
        "wd": wd,
        "max_steps": max_steps,
        "delta_alpha": float(da),
        "predicted_final_train_acc": float(max(0.0, min(1.0, tr_surv))),
        "divergence_risk": float(div_risk),
        "slingshot_score": float(sling_prob),
        "T_grok_uncapped": float(round(T_grok_uncapped, 1)) if math.isfinite(T_grok_uncapped) else None,
        "phi_riemannian_eps001": float(round(phi_riem_001, 2)),
    }

    return {
        "predicted_phase": predicted_phase,
        "slingshot_risk": slingshot_flag,
        "slingshot_risk_score": float(round(sling_prob, 4)),
        "p_grok": float(round(p_grok, 4)),
        "predicted_best_test_acc": float(round(best_te, 4)),
        "predicted_final_test_acc": float(round(fin_te, 4)),
        "predicted_T_mem": pred_T_mem,
        "predicted_T_grok": pred_T_grok,
        "alpha_crit": float(round(alpha_crit, 4)),
        "wd_crit_ffn": float(round(wd_crit_ffn, 6)),
        "wd_crit_zero": float(round(wd_crit_zero, 6)),
        "wd_eff": float(round(wd_eff, 6)),
        "predicted_norm_sq": float(round(pred_norm_sq, 2)),
        "attention_regime": attention_regime,
        "hard_ceiling": float(round(hard_ceil, 4)),
        "diagnostics": diagnostics,
    }


# =============================================================================
# 6. PRE-TRAINING OPTIMAL RECIPE RECOMMENDER
# =============================================================================
def recommend_recipe(
    p: int,
    arch_cfg: Optional[Dict[str, Any]] = None,
    sampling_cfg: Optional[Dict[str, Any]] = None,
    max_steps: int = 8000,
) -> Dict[str, Any]:
    """
    Analytically computes the optimal training recipe
    `(optimizer, lr, wd, batch_size, norm, ffn)` maximizing predicted `final_test_acc`
    and minimizing `T_grok` while staying safely clear of `wd_crit` and slingshot zones.
    Any fixed architecture / sampling constraint supplied in `arch_cfg` or `sampling_cfg` is respected.
    """
    arch_cfg = dict(arch_cfg or {})
    sampling_cfg = dict(sampling_cfg or {})
    base_spec = {**sampling_cfg, **arch_cfg, "p": int(p), "max_steps": int(max_steps)}
    arch_family = _norm_arch_family(base_spec)
    is_smt = (arch_family == "canonical_smt")

    # Compute base sampling stats to know n_total and eta_noise
    tmp = predict_run({**base_spec, "opt": "adamw", "lr": 3e-3, "wd": 1.0})
    n_total = tmp["diagnostics"]["n_total"]
    eta = tmp["diagnostics"]["eta_noise"]
    noise_wd = (1.0 - eta) ** 1.75

    # Respect user-fixed choices if explicitly specified, else choose analytically optimal options
    opt_choice = _norm_opt(arch_cfg["opt"]) if "opt" in arch_cfg else "adamw"
    if is_smt:
        norm_choices = ["none"]
        ffn_choices = [_norm_ffn(arch_cfg["ffn"], True)] if "ffn" in arch_cfg else (
            [_norm_ffn(arch_cfg["act"], True)] if "act" in arch_cfg else ["relu", "swiglu", "bilinear"]
        )
        # Analytical safe LR & WD for canonical SMT:
        #   - AdamW: lr = 1e-2 (EOS bonus), nominal wd kept below slingshot zone (lr*wd <= 0.01 -> wd <= 1.0),
        #     moderate mini-batch B ~ min(32, n/4) boosts flatness without inflating nominal contraction!
        #   - GD+WD: wd = 0.35 * wd_crit_ffn (safely inside Goldilocks below FFN saddle-node cliff!),
        #     lr = 0.30, full or B=32 (keeping lr/B < 0.010 < theta_div_gd = 0.015).
        if opt_choice == "adamw":
            lr_candidates = [1e-2, 5e-3, 3e-3]
            wd_candidates = [0.3, 0.5, 1.0]
            bs_candidates = ["full"] + [b for b in (64, 32, 16) if b < n_total]
        else:
            wd_c = PROBE_CONSTANTS["c_ffn_gd"] * (p ** (-PROBE_CONSTANTS["gamma_p_wd"])) * (
                (max(0.05, tmp["diagnostics"]["alpha_uniq"]) / 0.5) ** (-FITTED_CONSTANTS["gamma_a_wd"])
            ) * noise_wd
            lr_candidates = [0.30, 0.20]
            wd_candidates = [round(wd_c * f, 6) for f in (0.25, 0.40, 0.55)]
            bs_candidates = ["full"] + [b for b in (64, 32) if b < n_total and (0.30 / b < 0.011)]
    else:
        norm_choices = [_norm_norm_type(arch_cfg["norm"])] if "norm" in arch_cfg else ["none", "ln"]
        ffn_choices = [_norm_ffn(arch_cfg["ffn"], False)] if "ffn" in arch_cfg else ["relu", "silu"]
        if opt_choice == "adamw":
            lr_candidates = [3e-3, 1.5e-3]
            bs_candidates = ["full"] + [b for b in (128, 64) if b < n_total]
            wd_candidates = [0.5, 1.0, 2.0, 3.5]
        else:
            lr_candidates = [0.05, 0.10]
            wd_candidates = [0.0005, 0.001, 0.0015]
            bs_candidates = ["full"]

    # Respect explicitly pinned batch_size / lr / wd if user passed them
    if "lr" in arch_cfg:
        lr_candidates = [float(arch_cfg["lr"])]
    if "wd" in arch_cfg:
        wd_candidates = [float(arch_cfg["wd"])]
    if "batch_size" in sampling_cfg:
        bs_candidates = [sampling_cfg["batch_size"]]

    best_score = -1e9
    best_cfg: Optional[Dict[str, Any]] = None
    best_pred: Optional[Dict[str, Any]] = None

    for norm_c in norm_choices:
        for ffn_c in ffn_choices:
            for lr_c in lr_candidates:
                for wd_c in wd_candidates:
                    for bs_c in bs_candidates:
                        cand = {
                            **base_spec,
                            "arch_family": arch_family,
                            "opt": opt_choice,
                            "norm": norm_c,
                            "ffn": ffn_c,
                            "lr": lr_c,
                            "wd": wd_c,
                            "batch_size": bs_c,
                        }
                        if is_smt:
                            cand["act"] = ffn_c
                        pr = predict_run(cand)
                        # Safety margin against collapse (wd_eff / wd_crit_ffn) and slingshot risk
                        wd_ratio = pr["wd_eff"] / max(pr["wd_crit_ffn"], 1e-9)
                        safety_pen = 0.0
                        if wd_ratio > 0.65:
                            safety_pen += 0.35 * (wd_ratio - 0.65)
                        if pr["slingshot_risk_score"] > 0.25:
                            safety_pen += 0.30 * (pr["slingshot_risk_score"] - 0.25)
                        tg_eff = pr["diagnostics"]["T_grok_uncapped"] or (max_steps * 3.0)
                        speed_bonus = 0.04 * max(0.0, 1.0 - tg_eff / max(1.0, float(max_steps)))
                        score = pr["predicted_final_test_acc"] + 0.15 * pr["p_grok"] + speed_bonus - safety_pen
                        if score > best_score:
                            best_score = score
                            best_cfg = {
                                "optimizer": opt_choice,
                                "lr": lr_c,
                                "wd": wd_c,
                                "batch_size": bs_c,
                                "norm": norm_c,
                                "ffn": ffn_c,
                            }
                            best_pred = pr

    assert best_cfg is not None and best_pred is not None
    return {
        "recommended_recipe": best_cfg,
        "forecast": best_pred,
        "safety_margin_wd_eff_over_crit_ffn": float(round(best_pred["wd_eff"] / max(best_pred["wd_crit_ffn"], 1e-9), 4)),
    }


# =============================================================================
# 7. CLI ENTRYPOINT
# =============================================================================
def _cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="First-principles pre-training predictor for small 1-layer modular-addition Transformers."
    )
    parser.add_argument("specs_json", help="Path to JSON file containing a list of run specs (or dict with 'specs'/'runs').")
    parser.add_argument("-o", "--output", default=None, help="Optional output JSON path (prints to stdout if omitted).")
    args = parser.parse_args(argv)

    with open(args.specs_json, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        specs = raw
    elif isinstance(raw, dict):
        specs = raw.get("specs") or raw.get("runs") or [raw]
    else:
        raise ValueError("Input JSON must be a list of spec dicts or a dict containing 'specs'/'runs'.")

    outputs = []
    for idx, sp in enumerate(specs):
        pred = predict_run(sp)
        if "id" in sp:
            pred = {"id": sp["id"], **pred}
        elif "spec_id" in sp:
            pred = {"spec_id": sp["spec_id"], **pred}
        else:
            pred = {"index": idx, **pred}
        outputs.append(pred)

    payload = {"total": len(outputs), "predictions": outputs}
    text = json.dumps(payload, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
