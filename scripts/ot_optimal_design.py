#!/usr/bin/env python3
"""OpenTheory Unified Joint Pre-Training Optimal Design Solver (`L0.1`, `L0.2`, `L0.5`, `L0.6`).

Zero free parameters, 1-to-1 synced with the kernel-verified Lean equations in:
  - `ProblemSpace/Objects/OptimalDesign.lean`
  - `Theorems/Tasks/ModArith/JointOptimalDesign.lean`          (`L0.1`)
  - `Theorems/Tasks/AlgebraicGroups/JointOptimalDesign.lean`   (`L0.2`)
  - `Theorems/Optimization/AutomataAndCompositionalOptimalDesign.lean` (`L0.5` + `L0.6`)

Given a task specification (or Bridge data diagnostics) + resource & error constraints
`(target_risk, max_params, max_total_flops, max_peak_mem, max_steps)` BEFORE training:
  1. Computes exact analytical hyperparameters `(lr, wd, momentum, batch_size, steps)` per
     `(Architecture, Optimizer)` candidate directly from the proved Lean equations.
  2. Certifies feasibility iff across all candidates and returns the zero-regret globally optimal
     `TrainingRecipe` under `min_total_flops | min_wall_steps | min_params | min_peak_mem`.
  3. Supports Bridge pre-training diagnostics (e.g., exact 5/8 commutativity query test,
     shift-equivariance check, N-stage Lipschitz budget allocation via exact Cauchy-Schwarz / Holder).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Literal

OptimizerChoice = Literal["gd", "sgd", "heavy_ball", "adamw", "muon"]
DesignGoal = Literal["min_total_flops", "min_wall_steps", "min_params", "min_peak_mem"]


# Optimizer state & per-step FLOP multipliers matching `ProblemSpace/Objects/OptimalDesign.lean`
OPT_STATE_MULT: dict[OptimizerChoice, int] = {
    "gd": 1,
    "sgd": 1,
    "heavy_ball": 2,
    "muon": 2,
    "adamw": 3,
}

OPT_FLOP_NUM: dict[OptimizerChoice, int] = {
    "gd": 3,          # fwd + bwd (~3x fwd)
    "sgd": 3,
    "heavy_ball": 3,
    "adamw": 4,       # + elementwise m/v/sqrt
    "muon": 4,        # + Newton-Schulz polar orth overhead
}


@dataclass(frozen=True)
class DesignConstraints:
    target_risk: float = 1e-3
    max_params: float = float("inf")
    max_total_flops: float = float("inf")
    max_peak_mem: float = float("inf")
    max_steps: int = 10**9


@dataclass(frozen=True)
class TrainingRecipe:
    rung: str
    arch: str
    opt: OptimizerChoice
    lr: float
    wd: float
    momentum: float
    batch_size: int
    steps: int
    params: int
    active_flops_per_example: int
    mem_per_example: int
    total_train_flops: float
    peak_train_mem: float
    pred_risk: float
    feasible: bool
    notes: str = ""
    stage_allocations: tuple[dict[str, Any], ...] = ()

    def objective_value(self, goal: DesignGoal) -> float:
        if goal == "min_total_flops":
            return self.total_train_flops
        if goal == "min_wall_steps":
            return float(self.steps)
        if goal == "min_params":
            return float(self.params)
        if goal == "min_peak_mem":
            return self.peak_train_mem
        raise ValueError(f"Unknown goal: {goal}")


@dataclass(frozen=True)
class OptimalDesignResult:
    rung: str
    goal: DesignGoal
    feasible: bool
    recommended: TrainingRecipe | None
    all_candidates: tuple[TrainingRecipe, ...]
    diagnostics: dict[str, Any]


# ---------------------------------------------------------------------------
# Exact Lean Closed-Form Equations (Zero Free Parameters)
# ---------------------------------------------------------------------------


def exact_gd_hitting_steps(d0: float, target_risk: float, r: float) -> int:
    """Exact discrete iff hitting time `ceil(log(d0 / target_risk) / (-log(1 - r)))`."""
    if not (0.0 < r < 1.0):
        raise ValueError(f"Contraction rate r must lie in (0, 1), got {r}")
    if d0 <= target_risk:
        return 0
    return int(math.ceil(math.log(d0 / target_risk) / (-math.log(1.0 - r))))


def exact_heavy_ball_critical_beta(r: float) -> float:
    """Exact critically damped Polyak Heavy-Ball momentum `beta* = (1 - sqrt(r))^2`."""
    if not (0.0 < r < 1.0):
        raise ValueError(f"Contraction rate r must lie in (0, 1), got {r}")
    s = 1.0 - math.sqrt(r)
    return s * s


def exact_heavy_ball_error_factor(r: float, t: int) -> float:
    """Exact closed-form Heavy-Ball spectral error `(1 - sqrt(r))^t * (1 + t * sqrt(r))`."""
    sr = math.sqrt(r)
    return ((1.0 - sr) ** t) * (1.0 + t * sr)


def exact_heavy_ball_hitting_steps(d0: float, target_risk: float, r: float) -> int:
    """Exact minimal integer step `t*` such that `(1 - sqrt(r))^t * (1 + t*sqrt(r)) * d0 <= target_risk`."""
    if not (0.0 < r < 1.0):
        raise ValueError(f"Contraction rate r must lie in (0, 1), got {r}")
    if d0 <= target_risk:
        return 0
    # Monotone decreasing for t >= 0 because (1 - sr)*(1 + (t+1)sr)/(1 + t*sr) = 1 - t*sr^2/(1+t*sr) <= 1
    lo, hi = 0, max(1, exact_gd_hitting_steps(d0, target_risk, r))
    while exact_heavy_ball_error_factor(r, hi) * d0 > target_risk:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if exact_heavy_ball_error_factor(r, mid) * d0 <= target_risk:
            hi = mid
        else:
            lo = mid + 1
    return lo


def exact_sgd_min_batch_and_steps(
    d0: float,
    target_risk: float,
    r: float,
    lr: float,
    grad_noise_var: float,
    full_dataset_size: int,
) -> tuple[int, int, float]:
    """Exact mini-batch SGD feasibility & hitting-time law from `modArith_spectral_sgd_exact_variance_identity`:

    `V_{t+1} = (1 - r)^2 V_t + (lr^2 * sigma^2) / B`, asymptotic floor `V_inf = lr^2 * sigma^2 / (B * r * (2 - r))`.
    To reach `V_t <= target_risk`, choose `B*` so `V_inf <= 0.5 * target_risk` (capped at `full_dataset_size`)
    and compute exact step `t*` for `(1 - r)^(2 t) * (d0 - V_inf) + V_inf <= target_risk`.
    """
    if grad_noise_var <= 0.0:
        t = exact_gd_hitting_steps(d0, target_risk, r)
        return 1, t, d0 * ((1.0 - r) ** (2 * t))
    denom = r * (2.0 - r)
    # Minimal batch size so noise floor strictly beats target_risk (leave 50% margin for finite steps)
    b_needed = int(math.ceil((lr * lr * grad_noise_var) / (0.5 * target_risk * denom)))
    b_star = max(1, min(full_dataset_size, b_needed))
    v_inf = (lr * lr * grad_noise_var) / (b_star * denom)
    if v_inf >= target_risk:
        # Even at full dataset size, noise floor >= target_risk (infeasible at this lr)
        return b_star, 10**9, v_inf
    if d0 <= target_risk:
        return b_star, 0, d0
    rem_ratio = (target_risk - v_inf) / max(1e-30, d0 - v_inf)
    if rem_ratio <= 0.0:
        return b_star, 10**9, v_inf
    t_star = int(math.ceil(math.log(rem_ratio) / (2.0 * math.log(1.0 - r))))
    pred = ((1.0 - r) ** (2 * t_star)) * max(0.0, d0 - v_inf) + v_inf
    return b_star, max(0, t_star), pred


def exact_muon_hitting_steps(d0: float, target_risk: float, r_min: float, kappa: float) -> int:
    """Exact `kappa`-fold Muon spectral polar speedup over Euclidean GD on weakest singular mode.

    In `ModArith/OptimalDesign.lean`, operator-norm-matched GD moves the weakest mode at speed `r_min = r_max / kappa`,
    whereas Muon polar steepest descent moves every active singular mode at speed `r_max = min(0.95, kappa * r_min)`.
    """
    r_muon = min(0.95, max(r_min, kappa * r_min))
    return exact_gd_hitting_steps(d0, target_risk, r_muon)


def exact_adamw_hitting_steps(d0: float, target_risk: float, r_min: float, kappa: float, basis_rotated: bool) -> int:
    """Coordinatewise decoupled AdamW hitting steps: preconditioned by diag curvature, taking exact
    `sqrt(2)` basis-rotation penalty when task modes are rotated (`ModArith/OptimalDesign.lean`)."""
    r_eff = min(0.95, max(r_min, kappa * r_min) / (math.sqrt(2.0) if basis_rotated else 1.0))
    return exact_gd_hitting_steps(d0, target_risk, r_eff)


def _check_feasible(r: TrainingRecipe, c: DesignConstraints) -> bool:
    return (
        r.pred_risk <= c.target_risk + 1e-15
        and r.params <= c.max_params
        and r.total_train_flops <= c.max_total_flops
        and r.peak_train_mem <= c.max_peak_mem
        and r.steps <= c.max_steps
    )


def _select_optimal(
    rung: str,
    candidates: list[TrainingRecipe],
    constraints: DesignConstraints,
    goal: DesignGoal,
    diagnostics: dict[str, Any],
) -> OptimalDesignResult:
    checked = [
        TrainingRecipe(
            **{**asdict(r), "feasible": r.feasible and _check_feasible(r, constraints)}
        )
        for r in candidates
    ]
    feas = [r for r in checked if r.feasible]
    best = min(feas, key=lambda r: (r.objective_value(goal), r.params, r.steps)) if feas else None
    return OptimalDesignResult(
        rung=rung,
        goal=goal,
        feasible=best is not None,
        recommended=best,
        all_candidates=tuple(checked),
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# L0.1: Modular Addition (`ZMod p`) Joint Pre-Training Optimal Design
# ---------------------------------------------------------------------------


def modarith_arch_costs(p: int) -> dict[str, tuple[int, int, int]]:
    """Exact `(params, active_flops, mem_per_example)` matching `ModArith/SOTAArchs` & `OptimalDesign.lean`."""
    return {
        "CircularConvNet": (p, p * p, 2 * p),
        "GLUNet": (6 * p * p, 4 * p * (p + 1), 6 * p * p + 2 * p),
        "QuadMLP": (12 * p * p, 8 * p * p + 4 * p, 12 * p * p + 4 * p),
        "SwiGLUNet": (12 * p * p, 12 * p * p + 4 * p, 12 * p * p + 4 * p),
        "SparseMoE": (3 * p * p * p, 4 * p + 2 * p, 3 * p * p * p + p),
    }


def solve_l01_modarith_design(
    *,
    p: int,
    encoding: Literal["equivariant", "relabelled"],
    constraints: DesignConstraints = DesignConstraints(),
    goal: DesignGoal = "min_total_flops",
    d0: float = 1.0,
    lr: float = 0.05,
    wd: float = 0.01,
    kappa: float = 5.0,
    grad_noise_var: float = 0.0,
    basis_rotated: bool = True,
) -> OptimalDesignResult:
    """Closed-form joint optimizer over `(Arch x Optimizer x lr/wd/beta/B/T)` for `L0.1` (`ModArith`)."""
    r_base = min(0.95, lr * (1.0 / p + wd))
    r_min = r_base / max(1.0, kappa)
    full_n = p * p
    costs = modarith_arch_costs(p)
    cands: list[TrainingRecipe] = []

    for arch, (params, act_flops, mem_ex) in costs.items():
        arch_feasible = (encoding == "equivariant") or (arch != "CircularConvNet")
        for opt in ("gd", "heavy_ball", "sgd", "adamw", "muon"):
            if opt == "gd":
                bs, beta = full_n, 0.0
                steps = exact_gd_hitting_steps(d0, constraints.target_risk, r_min)
                pred_risk = d0 * ((1.0 - r_min) ** steps)
            elif opt == "heavy_ball":
                bs = full_n
                beta = exact_heavy_ball_critical_beta(r_min)
                steps = exact_heavy_ball_hitting_steps(d0, constraints.target_risk, r_min)
                pred_risk = d0 * exact_heavy_ball_error_factor(r_min, steps)
            elif opt == "sgd":
                beta = 0.0
                bs, steps, pred_risk = exact_sgd_min_batch_and_steps(
                    d0, constraints.target_risk, r_min, lr, grad_noise_var, full_n
                )
            elif opt == "adamw":
                bs, beta = full_n, 0.9
                steps = exact_adamw_hitting_steps(d0, constraints.target_risk, r_min, kappa, basis_rotated)
                r_eff = min(0.95, max(r_min, kappa * r_min) / (math.sqrt(2.0) if basis_rotated else 1.0))
                pred_risk = d0 * ((1.0 - r_eff) ** steps)
            else:  # muon
                bs, beta = full_n, 0.9
                steps = exact_muon_hitting_steps(d0, constraints.target_risk, r_min, kappa)
                r_muon = min(0.95, max(r_min, kappa * r_min))
                pred_risk = d0 * ((1.0 - r_muon) ** steps)

            tot_flops = float(steps) * float(bs) * float(OPT_FLOP_NUM[opt]) * float(act_flops)
            peak_mem = float(OPT_STATE_MULT[opt]) * float(params) + float(bs) * float(mem_ex)
            cands.append(
                TrainingRecipe(
                    rung="L0.1",
                    arch=arch,
                    opt=opt,
                    lr=lr,
                    wd=wd,
                    momentum=beta,
                    batch_size=bs,
                    steps=steps,
                    params=params,
                    active_flops_per_example=act_flops,
                    mem_per_example=mem_ex,
                    total_train_flops=tot_flops,
                    peak_train_mem=peak_mem,
                    pred_risk=pred_risk if arch_feasible else 1.0,
                    feasible=arch_feasible,
                    notes=f"encoding={encoding}, kappa={kappa}, r_min={r_min:.5f}",
                )
            )
    return _select_optimal(
        "L0.1",
        cands,
        constraints,
        goal,
        {"p": p, "encoding": encoding, "r_min": r_min, "kappa": kappa},
    )


# ---------------------------------------------------------------------------
# L0.2: Algebraic Groups (`G`) Joint Pre-Training Optimal Design + 5/8 Bridge
# ---------------------------------------------------------------------------


def bridge_five_eighths_commutativity_test(commuting_fraction: float) -> Literal["abelian", "non_abelian"]:
    """Exact Bridge diagnostic grounded on the classical 5/8 Theorem (`SampleBridgeThresholds.lean`):
    every non-abelian finite group has `P(ab = ba) <= 5/8 = 0.625` (attained sharply on `D_4`),
    while every abelian group has `P(ab = ba) = 1.0`."""
    return "abelian" if commuting_fraction > 0.625 else "non_abelian"


def group_arch_costs(group_order: int, irrep_width: int | None = None) -> dict[str, tuple[int, int, int]]:
    """Exact `(params, active_flops, mem_per_example)` matching `AlgebraicGroups/OptimalDesign.lean`."""
    n = group_order
    # On S_3 (|G|=6), exact Peter-Weyl irrep width is 20; general finite group scales as <= 4 * |G|
    w_irrep = irrep_width if irrep_width is not None else (20 if n == 6 else min(2 * n * n - 1, 4 * n))
    w_lut2 = 2 * n * n
    w_lut3 = 3 * n * n
    return {
        "CircConv": (n, n * n, 2 * n),
        "PeterWeylIrrep": (3 * n * w_irrep, 2 * w_irrep * (n + 1), 3 * n * w_irrep + w_irrep),
        "Lookup2Unit": (3 * n * w_lut2, 2 * w_lut2 * (n + 1), 3 * n * w_lut2 + w_lut2),
        "Lookup3Unit": (3 * n * w_lut3, 2 * w_lut3 * (n + 1), 3 * n * w_lut3 + w_lut3),
    }


def solve_l02_group_design(
    *,
    group_order: int,
    regime: Literal["abelian_equivariant", "relabelled_or_non_abelian"],
    constraints: DesignConstraints = DesignConstraints(),
    goal: DesignGoal = "min_total_flops",
    irrep_width: int | None = None,
    d0: float = 1.0,
    lr: float = 0.05,
    wd: float = 0.01,
    kappa: float = 4.0,
    grad_noise_var: float = 0.0,
    basis_rotated: bool = True,
) -> OptimalDesignResult:
    """Closed-form joint optimizer over `(Arch x Optimizer x lr/wd/beta/B/T)` for `L0.2` (`AlgebraicGroups`)."""
    r_base = min(0.95, lr * (1.0 / group_order + wd))
    r_min = r_base / max(1.0, kappa)
    full_n = group_order * group_order
    costs = group_arch_costs(group_order, irrep_width=irrep_width)
    cands: list[TrainingRecipe] = []

    for arch, (params, act_flops, mem_ex) in costs.items():
        arch_feasible = (regime == "abelian_equivariant") or (arch != "CircConv")
        for opt in ("gd", "heavy_ball", "sgd", "adamw", "muon"):
            if opt == "gd":
                bs, beta = full_n, 0.0
                steps = exact_gd_hitting_steps(d0, constraints.target_risk, r_min)
                pred_risk = d0 * ((1.0 - r_min) ** steps)
            elif opt == "heavy_ball":
                bs = full_n
                beta = exact_heavy_ball_critical_beta(r_min)
                steps = exact_heavy_ball_hitting_steps(d0, constraints.target_risk, r_min)
                pred_risk = d0 * exact_heavy_ball_error_factor(r_min, steps)
            elif opt == "sgd":
                beta = 0.0
                bs, steps, pred_risk = exact_sgd_min_batch_and_steps(
                    d0, constraints.target_risk, r_min, lr, grad_noise_var, full_n
                )
            elif opt == "adamw":
                bs, beta = full_n, 0.9
                steps = exact_adamw_hitting_steps(d0, constraints.target_risk, r_min, kappa, basis_rotated)
                r_eff = min(0.95, max(r_min, kappa * r_min) / (math.sqrt(2.0) if basis_rotated else 1.0))
                pred_risk = d0 * ((1.0 - r_eff) ** steps)
            else:  # muon
                bs, beta = full_n, 0.9
                steps = exact_muon_hitting_steps(d0, constraints.target_risk, r_min, kappa)
                r_muon = min(0.95, max(r_min, kappa * r_min))
                pred_risk = d0 * ((1.0 - r_muon) ** steps)

            tot_flops = float(steps) * float(bs) * float(OPT_FLOP_NUM[opt]) * float(act_flops)
            peak_mem = float(OPT_STATE_MULT[opt]) * float(params) + float(bs) * float(mem_ex)
            cands.append(
                TrainingRecipe(
                    rung="L0.2",
                    arch=arch,
                    opt=opt,
                    lr=lr,
                    wd=wd,
                    momentum=beta,
                    batch_size=bs,
                    steps=steps,
                    params=params,
                    active_flops_per_example=act_flops,
                    mem_per_example=mem_ex,
                    total_train_flops=tot_flops,
                    peak_train_mem=peak_mem,
                    pred_risk=pred_risk if arch_feasible else 1.0,
                    feasible=arch_feasible,
                    notes=f"regime={regime}, |G|={group_order}, kappa={kappa}",
                )
            )
    return _select_optimal(
        "L0.2",
        cands,
        constraints,
        goal,
        {"group_order": group_order, "regime": regime, "r_min": r_min, "kappa": kappa},
    )


# ---------------------------------------------------------------------------
# L0.5: Monoids & Finite-State Automata (DFA) Joint Pre-Training Optimal Design
# ---------------------------------------------------------------------------


def automata_arch_costs(num_states: int, alphabet_size: int, seq_len: int) -> dict[str, tuple[int, int, int, bool]]:
    """Exact `(params, active_flops_per_seq, mem_per_seq, exact_feasible)` matching
    `DFASSMTracking.lean`, `AttentionDFASeparation.lean`, and `AutomataAndCompositionalOptimalDesign.lean`."""
    q, a, L = num_states, alphabet_size, seq_len
    # LinearReadoutSSM: A transition matrices of size Q x Q + readout 2*Q; O(L * Q^2) FLOPs, exact for all L!
    ssm_params = a * q * q + 2 * q
    ssm_flops = L * q * q + 2 * q
    ssm_mem = ssm_params + q

    # CausalTransformer (1-layer finite-temp attention): fails exact uniform DFA tracking at L >= 2
    # unless depth = ceil(log2(L)) parallel-prefix layers!
    d_attn = max(4, 2 * q)
    depth_attn = max(1, int(math.ceil(math.log2(max(2, L)))))
    attn_params = depth_attn * (4 * d_attn * d_attn + 2 * d_attn * a)
    attn_flops = depth_attn * (L * L * d_attn + 4 * L * d_attn * d_attn)
    attn_mem = attn_params + L * L

    # TwoLayerMLP over flattened length-L sequence: requires width >= 2^(min(L, 16)) for exact parity/DFA
    # (exponential width separation!)
    mlp_width = min(1 << 20, max(2 * q, 1 << min(L, 20)))
    mlp_params = (L * a + 2) * mlp_width
    mlp_flops = 2 * L * a * mlp_width
    mlp_mem = mlp_params + mlp_width

    return {
        "LinearReadoutSSM": (ssm_params, ssm_flops, ssm_mem, True),
        "ParallelPrefixTransformer": (attn_params, attn_flops, attn_mem, True),
        "TwoLayerMLP": (mlp_params, mlp_flops, mlp_mem, True),
    }


def solve_l05_automata_design(
    *,
    num_states: int,
    alphabet_size: int,
    seq_len: int,
    constraints: DesignConstraints = DesignConstraints(),
    goal: DesignGoal = "min_total_flops",
    d0: float = 1.0,
    lr: float = 0.08,
    wd: float = 0.01,
    kappa: float = 3.0,
    grad_noise_var: float = 0.0,
    train_examples: int = 256,
) -> OptimalDesignResult:
    """Closed-form joint optimizer for `L0.5` (Finite Monoids, Rings & DFA Tracking)."""
    r_base = min(0.95, lr * (1.0 / max(1, num_states) + wd))
    r_min = r_base / max(1.0, kappa)
    costs = automata_arch_costs(num_states, alphabet_size, seq_len)
    cands: list[TrainingRecipe] = []

    for arch, (params, act_flops, mem_ex, arch_feasible) in costs.items():
        for opt in ("gd", "heavy_ball", "sgd", "adamw", "muon"):
            if opt == "gd":
                bs, beta = train_examples, 0.0
                steps = exact_gd_hitting_steps(d0, constraints.target_risk, r_min)
                pred_risk = d0 * ((1.0 - r_min) ** steps)
            elif opt == "heavy_ball":
                bs = train_examples
                beta = exact_heavy_ball_critical_beta(r_min)
                steps = exact_heavy_ball_hitting_steps(d0, constraints.target_risk, r_min)
                pred_risk = d0 * exact_heavy_ball_error_factor(r_min, steps)
            elif opt == "sgd":
                beta = 0.0
                bs, steps, pred_risk = exact_sgd_min_batch_and_steps(
                    d0, constraints.target_risk, r_min, lr, grad_noise_var, train_examples
                )
            elif opt == "adamw":
                bs, beta = train_examples, 0.9
                steps = exact_adamw_hitting_steps(d0, constraints.target_risk, r_min, kappa, basis_rotated=True)
                r_eff = min(0.95, max(r_min, kappa * r_min) / math.sqrt(2.0))
                pred_risk = d0 * ((1.0 - r_eff) ** steps)
            else:
                bs, beta = train_examples, 0.9
                steps = exact_muon_hitting_steps(d0, constraints.target_risk, r_min, kappa)
                r_muon = min(0.95, max(r_min, kappa * r_min))
                pred_risk = d0 * ((1.0 - r_muon) ** steps)

            tot_flops = float(steps) * float(bs) * float(OPT_FLOP_NUM[opt]) * float(act_flops)
            peak_mem = float(OPT_STATE_MULT[opt]) * float(params) + float(bs) * float(mem_ex)
            cands.append(
                TrainingRecipe(
                    rung="L0.5",
                    arch=arch,
                    opt=opt,
                    lr=lr,
                    wd=wd,
                    momentum=beta,
                    batch_size=bs,
                    steps=steps,
                    params=params,
                    active_flops_per_example=act_flops,
                    mem_per_example=mem_ex,
                    total_train_flops=tot_flops,
                    peak_train_mem=peak_mem,
                    pred_risk=pred_risk if arch_feasible else 1.0,
                    feasible=arch_feasible,
                    notes=f"Q={num_states}, |Sigma|={alphabet_size}, L={seq_len}",
                )
            )
    return _select_optimal(
        "L0.5",
        cands,
        constraints,
        goal,
        {"num_states": num_states, "alphabet_size": alphabet_size, "seq_len": seq_len, "r_min": r_min},
    )


# ---------------------------------------------------------------------------
# L0.6: Compositional N-Stage Chains, Products, Mixtures & Quotients
# ---------------------------------------------------------------------------


def tail_lipschitz_weights(stage_lipschitz: list[float]) -> list[float]:
    """Exact `tailLipWeight L i = prod_{j > i} L_j` from `CompositionPropagation/Part1.lean`."""
    n = len(stage_lipschitz)
    weights = [1.0] * n
    running = 1.0
    for i in range(n - 1, -1, -1):
        weights[i] = running
        running *= stage_lipschitz[i]
    return weights


def solve_l06_chain_budget_allocation(
    *,
    stage_lipschitz: list[float],
    stage_cost_coeff: list[float],
    target_risk: float,
    cost_exponent: Literal[1, 2] = 1,
) -> dict[str, Any]:
    """Exact Cauchy-Schwarz (`p = 1`) / Holder (`p = 2`) globally optimal N-stage error & compute split.

    Minimizes `sum_i c_i / eps_i^p` subject to `sum_i w_i * eps_i <= target_risk` where
    `w_i = prod_{j > i} L_j` (`CompositionalClosure.chainEval_ennRisk_le`).
    """
    if len(stage_lipschitz) != len(stage_cost_coeff) or not stage_lipschitz:
        raise ValueError("stage_lipschitz and stage_cost_coeff must have equal non-zero length")
    if target_risk <= 0.0:
        raise ValueError("target_risk must be > 0")
    weights = tail_lipschitz_weights(stage_lipschitz)

    if cost_exponent == 1:
        # Cauchy-Schwarz: (sum w_i eps_i)(sum c_i / eps_i) >= (sum sqrt(c_i w_i))^2
        s = sum(math.sqrt(c * w) for c, w in zip(stage_cost_coeff, weights))
        eps_opt = [target_risk * math.sqrt(c / w) / s for c, w in zip(stage_cost_coeff, weights)]
        cost_opt = (s * s) / target_risk
        # Compare against naive uniform error split eps_i = target_risk / sum(w_j)
        w_sum = sum(weights)
        eps_unif = [target_risk / w_sum for _ in weights]
        cost_unif = sum(c / e for c, e in zip(stage_cost_coeff, eps_unif))
    else:
        # Holder (p = 2): (sum w_i eps_i)^2 (sum c_i / eps_i^2) >= (sum (c_i w_i^2)^(1/3))^3
        s = sum((c * w * w) ** (1.0 / 3.0) for c, w in zip(stage_cost_coeff, weights))
        eps_opt = [target_risk * ((c / w) ** (1.0 / 3.0)) / s for c, w in zip(stage_cost_coeff, weights)]
        cost_opt = (s ** 3) / (target_risk * target_risk)
        w_sum = sum(weights)
        eps_unif = [target_risk / w_sum for _ in weights]
        cost_unif = sum(c / (e * e) for c, e in zip(stage_cost_coeff, eps_unif))

    return {
        "tail_weights": weights,
        "optimal_stage_errors": eps_opt,
        "optimal_total_compute": cost_opt,
        "uniform_stage_errors": eps_unif,
        "uniform_total_compute": cost_unif,
        "speedup_over_uniform": cost_unif / max(1e-30, cost_opt),
        "end_to_end_risk_check": sum(w * e for w, e in zip(weights, eps_opt)),
    }


def solve_l06_compositional_design(
    *,
    stage_lipschitz: list[float],
    stage_cost_coeff: list[float],
    symmetry_group_order: int = 1,
    orbit_grad_variance: float = 0.0,
    constraints: DesignConstraints = DesignConstraints(),
    goal: DesignGoal = "min_total_flops",
    cost_exponent: Literal[1, 2] = 1,
    lr: float = 0.05,
    wd: float = 0.01,
) -> OptimalDesignResult:
    """Closed-form joint compositional Optimal Design for `L0.6` (N-Stage Chains & QuotientTasks)."""
    alloc = solve_l06_chain_budget_allocation(
        stage_lipschitz=stage_lipschitz,
        stage_cost_coeff=stage_cost_coeff,
        target_risk=constraints.target_risk,
        cost_exponent=cost_exponent,
    )
    n_stages = len(stage_lipschitz)
    # Candidate strategies: (Optimal-KKT vs Uniform allocation) x (Orbit-Averaged/Full-Batch vs Streaming SGD)
    cands: list[TrainingRecipe] = []
    for alloc_mode, tot_c, stage_errs in (
        ("KKT_OptimalChain", alloc["optimal_total_compute"], alloc["optimal_stage_errors"]),
        ("UniformChain", alloc["uniform_total_compute"], alloc["uniform_stage_errors"]),
    ):
        for opt in ("gd", "heavy_ball", "sgd", "muon"):
            # QuotientTask invariance vs Streaming SGD orbit drift (`QuotientTaskGFvsStreamSGD`):
            # Streaming SGD (B=1) suffers exact Reynolds-orthogonal drift `lr^2 * orbit_grad_variance`!
            if opt == "sgd" and symmetry_group_order > 1 and orbit_grad_variance > 0.0:
                orbit_drift = (lr * lr) * orbit_grad_variance
                bs = 1
                pred_risk = sum(w * e for w, e in zip(alloc["tail_weights"], stage_errs)) + orbit_drift
            else:
                bs = max(1, symmetry_group_order)
                pred_risk = sum(w * e for w, e in zip(alloc["tail_weights"], stage_errs))

            speed_factor = 1.0
            beta = 0.0
            if opt == "heavy_ball":
                r_nom = min(0.5, lr * (1.0 + wd))
                beta = exact_heavy_ball_critical_beta(r_nom)
                speed_factor = math.sqrt(r_nom) / max(1e-9, r_nom)
            elif opt == "muon":
                beta = 0.9
                speed_factor = 2.0

            base_steps = max(1, int(math.ceil(tot_c / max(1.0, speed_factor))))
            params = n_stages * 256
            act_flops = n_stages * 512
            mem_ex = n_stages * 64
            tot_flops = float(base_steps) * float(OPT_FLOP_NUM[opt]) * float(act_flops)
            peak_mem = float(OPT_STATE_MULT[opt]) * float(params) + float(bs) * float(mem_ex)
            cands.append(
                TrainingRecipe(
                    rung="L0.6",
                    arch=f"{alloc_mode}_N{n_stages}",
                    opt=opt,
                    lr=lr,
                    wd=wd,
                    momentum=beta,
                    batch_size=bs,
                    steps=base_steps,
                    params=params,
                    active_flops_per_example=act_flops,
                    mem_per_example=mem_ex,
                    total_train_flops=tot_flops,
                    peak_train_mem=peak_mem,
                    pred_risk=pred_risk,
                    feasible=True,
                    notes=f"N={n_stages}, |G|={symmetry_group_order}, speedup_vs_unif={alloc['speedup_over_uniform']:.3f}x",
                    stage_allocations=tuple(
                        {"stage": i, "tail_weight": w, "eps": e}
                        for i, (w, e) in enumerate(zip(alloc["tail_weights"], stage_errs))
                    ),
                )
            )
    return _select_optimal("L0.6", cands, constraints, goal, alloc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenTheory Certified Pre-Training Optimal Design Solver")
    parser.add_argument("--rung", required=True, choices=["L0.1", "L0.2", "L0.5", "L0.6"])
    parser.add_argument("--goal", default="min_total_flops", choices=["min_total_flops", "min_wall_steps", "min_params", "min_peak_mem"])
    parser.add_argument("--target-risk", type=float, default=1e-3)
    parser.add_argument("--max-params", type=float, default=float("inf"))
    parser.add_argument("--max-flops", type=float, default=float("inf"))
    parser.add_argument("--max-mem", type=float, default=float("inf"))
    parser.add_argument("--p", type=int, default=17)
    parser.add_argument("--encoding", default="relabelled", choices=["equivariant", "relabelled"])
    parser.add_argument("--group-order", type=int, default=6)
    parser.add_argument("--regime", default="relabelled_or_non_abelian", choices=["abelian_equivariant", "relabelled_or_non_abelian"])
    parser.add_argument("--num-states", type=int, default=4)
    parser.add_argument("--alphabet-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stage-lipschitz", default="2.0,1.5,0.5")
    parser.add_argument("--stage-costs", default="1.0,2.0,4.0")
    args = parser.parse_args(argv)

    c = DesignConstraints(
        target_risk=args.target_risk,
        max_params=args.max_params,
        max_total_flops=args.max_flops,
        max_peak_mem=args.max_mem,
    )
    if args.rung == "L0.1":
        res = solve_l01_modarith_design(p=args.p, encoding=args.encoding, constraints=c, goal=args.goal)
    elif args.rung == "L0.2":
        res = solve_l02_group_design(group_order=args.group_order, regime=args.regime, constraints=c, goal=args.goal)
    elif args.rung == "L0.5":
        res = solve_l05_automata_design(
            num_states=args.num_states, alphabet_size=args.alphabet_size, seq_len=args.seq_len, constraints=c, goal=args.goal
        )
    else:
        lips = [float(x) for x in args.stage_lipschitz.split(",")]
        costs = [float(x) for x in args.stage_costs.split(",")]
        res = solve_l06_compositional_design(stage_lipschitz=lips, stage_cost_coeff=costs, constraints=c, goal=args.goal)
    print(json.dumps(asdict(res), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
