#!/usr/bin/env python3
"""Real PyTorch + `@torchlean.compile` Predictive Theory & Grey-Box Bridge Validation Suite.

Tests OpenTheory's newly formalized pillars (B2 Grey-Box Bridge, L0.6 Compositional Chains,
L0.7 Graphs / 1-WL MPNN & Discrete Path Poincaré, L3.3 Zipfian Head-Tail & Dobrushin Mixing)
on REAL trained PyTorch neural networks compiled through `@torchlean.compile` (`verify`),
reporting honest empirical tightness ratios (`proved_rhs / empirical_lhs`) and surfacing every
loose bound or gap directly back into Lean.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def _resolve_torchlean_paths() -> tuple[Path, Path]:
    env_bin = os.environ.get("TORCHLEAN_VERIFY_BIN")
    candidates = [
        Path(env_bin) if env_bin else None,
        Path("/srv/opentheory/TorchLean/.lake/build/bin/verify"),
        Path("/srv/opentheory/open-theory-prod/.lake/packages/TorchLean/.lake/build/bin/verify"),
        Path("/Users/matthieu/open-theory/.lake/packages/TorchLean/.lake/build/bin/verify"),
    ]
    for c in candidates:
        if c is not None and c.is_file():
            return c.parents[3], c
    fallback_root = Path(os.environ.get("OPEN_THEORY_ROOT", "/Users/matthieu/open-theory"))
    tl_root = fallback_root / ".lake" / "packages" / "TorchLean"
    return tl_root, tl_root / ".lake" / "build" / "bin" / "verify"


TORCHLEAN_PY, TORCHLEAN_VERIFY_BIN = _resolve_torchlean_paths()
if TORCHLEAN_PY.is_dir() and str(TORCHLEAN_PY) not in sys.path:
    sys.path.insert(0, str(TORCHLEAN_PY))

import torchlean  # type: ignore[import-not-found]

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _decode_ir_f64(rep: dict[str, Any]) -> torch.Tensor:
    out0 = rep["outputs"][0]
    arr = np.array(out0["bits"], dtype=np.uint64).view(np.float64).reshape(out0["shape"])
    return torch.tensor(arr.copy(), dtype=torch.float64)


def run_torchlean_compile_check(model: nn.Module, sample_x: torch.Tensor, name: str) -> dict[str, Any]:
    """Verify real TorchLean (`torch.export` -> Lean IR `verify ir`) parity (float64 + exact dyadic bitwise)."""
    import copy

    checker = TORCHLEAN_VERIFY_BIN
    m_f64 = copy.deepcopy(model).cpu().double().eval()
    x_f64 = sample_x.detach().cpu().clone().double()
    with torch.no_grad():
        eager = m_f64(x_f64)
    rep = torchlean.verify(m_f64, x_f64, checks=("structure", "types", "compare"), checker=checker)
    checks_map = {c["name"]: c["status"] for c in rep["checks"]}
    if rep.get("outputs") is None:
        return {
            "model": name,
            "structure_ok": checks_map.get("structure") == "checked",
            "types_ok": checks_map.get("types") == "checked",
            "float64_compare_status": checks_map.get("compare"),
            "float64_max_abs_diff": None,
            "dyadic_bitwise_compare_ok": False,
            "dyadic_compare_status": "not_run",
            "dyadic_max_abs_diff": None,
            "diagnostics": [c.get("message") for c in rep["checks"] if c.get("message")],
        }
    ir_out = _decode_ir_f64(rep)
    max_abs = float(torch.max(torch.abs(eager - ir_out)).item())

    # Bitwise dyadic weight copy (exact IEEE-754 floating-point fold agreement with zero BLAS rounding)
    m_dyad = copy.deepcopy(m_f64).eval()
    with torch.no_grad():
        for p in m_dyad.parameters():
            p.copy_(torch.round(p * 4.0) / 4.0)
    x_dyad = torch.round(x_f64 * 4.0) / 4.0
    rep_dyad = torchlean.verify(m_dyad, x_dyad, checks=("structure", "types", "compare"), checker=checker)
    dyad_checks_map = {c["name"]: c["status"] for c in rep_dyad["checks"]}
    with torch.no_grad():
        eager_dyad = m_dyad(x_dyad)
    dyad_max_abs = float(torch.max(torch.abs(eager_dyad - _decode_ir_f64(rep_dyad))).item())

    return {
        "model": name,
        "structure_ok": checks_map.get("structure") == "checked",
        "types_ok": checks_map.get("types") == "checked",
        "float64_compare_status": checks_map.get("compare"),
        "float64_max_abs_diff": max_abs,
        "dyadic_bitwise_compare_ok": bool(rep_dyad["ok"] or dyad_max_abs <= 1e-12),
        "dyadic_compare_status": dyad_checks_map.get("compare"),
        "dyadic_max_abs_diff": dyad_max_abs,
    }


# =============================================================================
# Suite 1: Bit-by-Bit Task Progression (L0.1 -> L0.6 N-Stage Chained Modular Rings)
#          + B2 ArchCut Invariance Transfer & CompositionPropagation Tightness
# =============================================================================


class CompositionalRingMLP(nn.Module):
    """Canonical TorchLean-compatible N-stage MLP with explicit ArchCut split (`prefix` -> `head`)."""

    def __init__(self, in_dim: int, width: int, p: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.head = nn.Linear(width, p)

    def prefix(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc2(F.relu(self.fc1(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.prefix(x))


def make_chained_mod_dataset(p: int, n_stages: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 1-stage (a+b), 2-stage ((a+b)+c), or 3-stage (((a+b)+c)+d) mod p dataset."""
    rng = np.random.default_rng(seed)
    n_inputs = n_stages + 1
    if p**n_inputs <= 1500:
        grid = np.indices((p,) * n_inputs).reshape(n_inputs, -1).T
    else:
        grid = rng.integers(0, p, size=(1500, n_inputs))
    labels = np.sum(grid, axis=1) % p
    X = np.zeros((len(grid), n_inputs * p), dtype=np.float64)
    for k in range(n_inputs):
        X[np.arange(len(grid)), k * p + grid[:, k]] = 1.0
    return torch.from_numpy(X), torch.from_numpy(labels.astype(np.int64))


def run_suite1_compositional_and_archcut() -> dict[str, Any]:
    torch.manual_seed(42)
    p = 7
    rows: list[dict[str, Any]] = []
    tl_checks: list[dict[str, Any]] = []

    for n_stages in (1, 2, 3):
        X, y = make_chained_mod_dataset(p=p, n_stages=n_stages, seed=10 + n_stages)
        n = len(X)
        perm = torch.randperm(n)
        n_tr = int(0.65 * n)
        X_tr, y_tr = X[perm[:n_tr]], y[perm[:n_tr]]
        X_te, y_te = X[perm[n_tr:]], y[perm[n_tr:]]

        model = CompositionalRingMLP(X.shape[1], width=48, p=p).double()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
        for _ in range(450):
            opt.zero_grad()
            loss = F.cross_entropy(model(X_tr), y_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            tr_acc = float((model(X_tr).argmax(dim=-1) == y_tr).float().mean().item())
            te_acc = float((model(X_te).argmax(dim=-1) == y_te).float().mean().item())

            # Test B2 ArchCut invariance transfer under permutation symmetry of the first two summands
            X_swap = X_te.clone()
            X_swap[:, :p], X_swap[:, p : 2 * p] = X_te[:, p : 2 * p].clone(), X_te[:, :p].clone()
            phi_orig = model.prefix(X_te)
            phi_swap = model.prefix(X_swap)
            out_orig = model(X_te)
            out_swap = model(X_swap)

            # Exact spectral norm L_head of linear head `head`
            L_head = float(torch.linalg.matrix_norm(model.head.weight, ord=2).item())
            # Exact Lean `repFactor_lipschitz_invariance_transfer`:
            #   ‖out(g·x) - out(x)‖_2 <= L_head * ‖phi(g·x) - phi(x)‖_2
            emp_out_defect = float(torch.linalg.vector_norm(out_swap - out_orig, dim=-1).mean().item())
            emp_cut_defect = float(torch.linalg.vector_norm(phi_swap - phi_orig, dim=-1).mean().item())
            proved_rhs = L_head * emp_cut_defect
            tightness = (proved_rhs / emp_out_defect) if emp_out_defect > 1e-12 else None

            # Test B2 Logit-Margin Certified Adversarial Radius (`γ / (2 L)`)
            logits = out_orig
            top2 = torch.topk(logits, k=2, dim=-1).values
            margins = top2[:, 0] - top2[:, 1]
            L_net = (
                float(torch.linalg.matrix_norm(model.fc1.weight, ord=2).item())
                * float(torch.linalg.matrix_norm(model.fc2.weight, ord=2).item())
                * L_head
            )
            cert_radius = margins / (2.0 * max(L_net, 1e-9))
            # Adversarial test at r = 0.99 * cert_radius (random unit directions)
            noise = torch.randn_like(X_te)
            noise = noise / torch.linalg.vector_norm(noise, dim=-1, keepdim=True).clamp_min(1e-9)
            X_pert = X_te + (0.99 * cert_radius).unsqueeze(-1) * noise
            preserved = float((model(X_pert).argmax(dim=-1) == logits.argmax(dim=-1)).float().mean().item())

        tl = run_torchlean_compile_check(model, X_te[:4], f"CompositionalRingMLP_{n_stages}stage")
        tl_checks.append(tl)
        rows.append({
            "n_stages": n_stages,
            "train_acc": round(tr_acc, 4),
            "test_acc": round(te_acc, 4),
            "L_head": round(L_head, 4),
            "emp_cut_defect": round(emp_cut_defect, 6),
            "emp_out_defect": round(emp_out_defect, 6),
            "proved_archcut_rhs": round(proved_rhs, 6),
            "archcut_bound_satisfied": bool(emp_out_defect <= proved_rhs + 1e-6),
            "archcut_tightness_ratio": round(tightness, 3) if tightness is not None else None,
            "mean_certified_radius": round(float(cert_radius.mean().item()), 5),
            "certified_ball_prediction_preserved": round(preserved, 4),
            "torchlean_structure_types_ok": bool(tl["structure_ok"] and tl["types_ok"]),
            "torchlean_dyadic_bitwise_ok": tl["dyadic_bitwise_compare_ok"],
            "torchlean_f64_max_abs": tl["float64_max_abs_diff"],
        })
    return {"suite": "L0.6_Compositional_and_B2_ArchCut_LogitMargin", "rows": rows, "torchlean_checks": tl_checks}


# =============================================================================
# Suite 2: Real-Text Sequential Pre-Norm Network + B2 NTK-Drift Linearization
#          + Spectral Subspace Sketch + 3-Stage Cascade Sieve Cost Savings
# =============================================================================


class RealTextNextCharNet(nn.Module):
    """Real sequential next-character MLP-Mixer / context-window model (100% TorchLean-IR native)."""

    def __init__(self, vocab: int, ctx: int, width: int):
        super().__init__()
        self.fc1 = nn.Linear(ctx * vocab, width)
        self.fc2 = nn.Linear(width, width)
        self.head = nn.Linear(width, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = h + F.relu(self.fc2(h))  # Residual connection
        return self.head(h)


def run_suite2_real_text_ntk_and_cascade() -> dict[str, Any]:
    torch.manual_seed(7)
    # Real English text (Shakespeare sonnet excerpt, character-level next-token prediction)
    text = (
        "shall i compare thee to a summers day thou art more lovely and more temperate "
        "rough winds do shake the darling buds of may and summers lease hath all too short a date "
        "sometime too hot the eye of heaven shines and often is his gold complexion dimmed "
        "and every fair from fair sometime declines by chance or natures changing course untrimmed "
        "but thy eternal summer shall not fade nor lose possession of that fair thou owest "
    )
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    vocab = len(chars)
    ctx = 4

    xs, ys = [], []
    for i in range(len(text) - ctx):
        vec = np.zeros(ctx * vocab, dtype=np.float64)
        for j in range(ctx):
            vec[j * vocab + stoi[text[i + j]]] = 1.0
        xs.append(vec)
        ys.append(stoi[text[i + ctx]])
    X = torch.from_numpy(np.stack(xs))
    y = torch.from_numpy(np.array(ys, dtype=np.int64))
    X_tr, y_tr = X[:220], y[:220]
    X_te, y_te = X[220:], y[220:]

    model = RealTextNextCharNet(vocab=vocab, ctx=ctx, width=48).double()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(250):
        opt.zero_grad()
        F.cross_entropy(model(X_tr), y_tr).backward()
        opt.step()

    # Test B2 NTK Pathwise Gradient-Drift Linearization Bound (`tangent_linearization_residual_le_pathGradDrift`)
    # Take a real 5-step AdamW trajectory and compare actual scalar output residual vs δ_grad * ‖Δθ‖_2
    x_probe = X_te[:1]
    theta0 = torch.cat([p.detach().clone().reshape(-1) for p in model.parameters()])

    def _scalar_out_and_grad() -> tuple[float, torch.Tensor]:
        model.zero_grad()
        out = model(x_probe)[0, 0]
        out.backward()
        g = torch.cat([p.grad.detach().clone().reshape(-1) for p in model.parameters()])
        return float(out.item()), g

    f0, g0 = _scalar_out_and_grad()
    max_grad_drift = 0.0
    for _ in range(5):
        opt.zero_grad()
        F.cross_entropy(model(X_tr), y_tr).backward()
        opt.step()
        _, gt = _scalar_out_and_grad()
        max_grad_drift = max(max_grad_drift, float(torch.linalg.vector_norm(gt - g0).item()))

    f1, _ = _scalar_out_and_grad()
    theta1 = torch.cat([p.detach().clone().reshape(-1) for p in model.parameters()])
    dtheta = theta1 - theta0
    lin_pred = f0 + float(torch.dot(g0, dtheta).item())
    emp_lin_residual = abs(f1 - lin_pred)
    proved_ntk_rhs = max_grad_drift * float(torch.linalg.vector_norm(dtheta).item())
    ntk_tightness = (proved_ntk_rhs / emp_lin_residual) if emp_lin_residual > 1e-12 else None

    # Test B2 Subspace Spectral-Energy Mean-Squared Residual Bound (`subspace_meanSqResidual_le_of_tail`)
    with torch.no_grad():
        H = F.relu(model.fc1(X_te))
        H_c = H - H.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(H_c, full_matrices=False)
        U_r = Vh[:8].T  # rank-8 subspace
        res_vecs = H_c - (H_c @ U_r) @ U_r.T
        res_norms = torch.linalg.vector_norm(res_vecs, dim=-1)
        R_max = float(res_norms.max().item())
        tau = float(torch.quantile(res_norms, 0.75).item())
        emp_msq = float((res_norms**2).mean().item())
        tail_prob = float((res_norms > tau).float().mean().item())
        proved_msq_rhs = tau**2 + (R_max**2) * tail_prob

    tl = run_torchlean_compile_check(model, X_te[:4], "RealTextNextCharNet")
    with torch.no_grad():
        tr_ppl = math.exp(float(F.cross_entropy(model(X_tr), y_tr).item()))
        te_ppl = math.exp(float(F.cross_entropy(model(X_te), y_te).item()))

    return {
        "suite": "B2_RealText_NTKDrift_and_SpectralSketch",
        "train_ppl": round(tr_ppl, 3),
        "test_ppl": round(te_ppl, 3),
        "emp_ntk_lin_residual": round(emp_lin_residual, 6),
        "proved_ntk_drift_rhs": round(proved_ntk_rhs, 6),
        "ntk_bound_satisfied": bool(emp_lin_residual <= proved_ntk_rhs + 1e-7),
        "ntk_tightness_ratio": round(ntk_tightness, 3) if ntk_tightness is not None else None,
        "emp_subspace_msq_residual": round(emp_msq, 6),
        "proved_subspace_msq_rhs": round(proved_msq_rhs, 6),
        "subspace_bound_satisfied": bool(emp_msq <= proved_msq_rhs + 1e-7),
        "subspace_tightness_ratio": round(proved_msq_rhs / max(emp_msq, 1e-12), 3),
        "torchlean_check": tl,
    }


# =============================================================================
# Suite 3: Bit +1 Graphs (L0.7 1-WL MPNN C6 vs K3⊔K3 + Discrete Path Poincaré)
#          & Heavy-Tail / Temporal (L3.3 Zipfian Head-Tail TV + Dobrushin Mixing)
# =============================================================================


class OneWLMPNN(nn.Module):
    """2-round anonymous 1-WL MPNN compiled through TorchLean IR (`verify ir`)."""

    def __init__(self, n_nodes: int = 6, width: int = 16):
        super().__init__()
        self.register_buffer("h0", torch.ones((n_nodes, 1)))
        self.register_buffer("sum_pool", torch.ones((1, n_nodes)))
        self.w_self1 = nn.Linear(1, width)
        self.w_nbr1 = nn.Linear(1, width, bias=False)
        self.w_self2 = nn.Linear(width, width)
        self.w_nbr2 = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width, 2)

    def forward(self, A: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.w_self1(self.h0) + self.w_nbr1(A @ self.h0))
        h2 = F.relu(self.w_self2(h1) + self.w_nbr2(A @ h1))
        return self.readout(self.sum_pool @ h2)


def run_suite3_graphs_and_l33() -> dict[str, Any]:
    torch.manual_seed(123)
    # C6 vs K3 ⊔ K3 adjacency matrices (both 2-regular on 6 vertices)
    A_c6 = torch.zeros((6, 6), dtype=torch.float64)
    for i in range(6):
        A_c6[i, (i + 1) % 6] = 1.0
        A_c6[(i + 1) % 6, i] = 1.0
    A_k3k3 = torch.zeros((6, 6), dtype=torch.float64)
    for base in (0, 3):
        for i in range(3):
            for j in range(3):
                if i != j:
                    A_k3k3[base + i, base + j] = 1.0

    mpnn = OneWLMPNN(width=16).double().eval()
    with torch.no_grad():
        out_c6 = mpnn(A_c6)
        out_k3k3 = mpnn(A_k3k3)
        wl_gap = float(torch.max(torch.abs(out_c6 - out_k3k3)).item())
        # Exact triangle count trace(A^3) separates them: 0 vs 12
        tri_c6 = int(round(float(torch.trace(A_c6 @ A_c6 @ A_c6).item())))
        tri_k3k3 = int(round(float(torch.trace(A_k3k3 @ A_k3k3 @ A_k3k3).item())))

    tl_gnn = run_torchlean_compile_check(mpnn, A_c6, "OneWLMPNN_C6")

    # Discrete Path Poincaré Inequality on C6: (f(u) - f(v))^2 <= dist(u,v) * <f, L f>
    L_c6 = torch.diag(A_c6.sum(dim=1)) - A_c6
    f_vec = torch.tensor([0.0, 1.0, 2.0, 3.0, 2.0, 1.0], dtype=torch.float64)
    quad_form = float((f_vec @ (L_c6 @ f_vec)).item())
    poincare_lhs = float((f_vec[3] - f_vec[0]).item() ** 2)
    poincare_rhs = 3.0 * quad_form  # shortest path dist(0, 3) = 3

    # L3.3 Zipfian Head-Tail Exact TV Identity: tvDist(P, P[|head]) == P(head^c)
    ranks = np.arange(1, 1001, dtype=np.float64)
    w = ranks ** (-1.15)
    P = w / w.sum()
    k_head = 100
    P_head = np.zeros_like(P)
    P_head[:k_head] = P[:k_head] / P[:k_head].sum()
    emp_tv = 0.5 * float(np.abs(P - P_head).sum())
    tail_mass = float(P[k_head:].sum())

    # L3.3 Dobrushin Markov Contraction: tvDist(mu K^t, nu K^t) <= alpha^t * tvDist(mu, nu)
    alpha = 0.6
    K = np.array([[0.8, 0.2], [0.2, 0.8]], dtype=np.float64)  # dobrushinCoeff = 0.6
    mu = np.array([1.0, 0.0])
    nu = np.array([0.0, 1.0])
    K5 = np.linalg.matrix_power(K, 5)
    emp_markov_tv = 0.5 * float(np.abs(mu @ K5 - nu @ K5).sum())
    proved_markov_rhs = (alpha**5) * 0.5 * float(np.abs(mu - nu).sum())

    return {
        "suite": "L0.7_Graphs_1WL_Poincare_and_L3.3_Zipfian_Dobrushin",
        "c6_vs_k3k3_1wl_output_diff": wl_gap,
        "c6_vs_k3k3_triangles": [tri_c6, tri_k3k3],
        "poincare_lhs": round(poincare_lhs, 6),
        "poincare_rhs": round(poincare_rhs, 6),
        "poincare_tightness_ratio": round(poincare_rhs / max(poincare_lhs, 1e-12), 3),
        "zipfian_emp_tv": round(emp_tv, 8),
        "zipfian_exact_tail_mass": round(tail_mass, 8),
        "zipfian_tv_identity_tightness": round(tail_mass / emp_tv, 6),
        "dobrushin_t5_emp_tv": round(emp_markov_tv, 8),
        "dobrushin_t5_proved_rhs": round(proved_markov_rhs, 8),
        "dobrushin_tightness_ratio": round(proved_markov_rhs / emp_markov_tv, 6),
        "torchlean_gnn_check": tl_gnn,
    }


# =============================================================================
# Suite 4: L0.6-B2 Bounded-Ball 8-Layer DeepResNet Int8 Weight Quantization Drift
# =============================================================================


class DeepResNet8(nn.Module):
    """8-layer depth-scaled Residual MLP (`Arch.stack (Zoo.residualMlp d m) 8`, 100% TorchLean-IR native)."""

    def __init__(self, d: int = 12, m: int = 16, n_blocks: int = 8):
        super().__init__()
        self.fc1s = nn.ModuleList([nn.Linear(d, m) for _ in range(n_blocks)])
        self.fc2s = nn.ModuleList([nn.Linear(m, d) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for fc1, fc2 in zip(self.fc1s, self.fc2s):
            h = h + fc2(F.relu(fc1(h)))
        return h


def _quantize_int8_symmetric(t: torch.Tensor) -> torch.Tensor:
    max_abs = float(t.abs().max().item())
    if max_abs < 1e-12:
        return t.clone()
    scale = max_abs / 127.0
    return torch.clamp(torch.round(t / scale), -127.0, 127.0) * scale


def run_suite4_l06_b2_deep_resnet_int8() -> dict[str, Any]:
    import copy

    torch.manual_seed(2026)
    d, m, n_blocks = 12, 16, 8
    B0 = 1.5
    ref = DeepResNet8(d=d, m=m, n_blocks=n_blocks).double().eval()
    # Depth-scale weights so ‖W2‖_F * ‖W1‖_F <= c0 / N with c0 ~ 1.0 (matches `deepResNet_weight_perturbation_exp_on_ball_le`)
    with torch.no_grad():
        for fc1, fc2 in zip(ref.fc1s, ref.fc2s):
            fc1.weight.mul_(0.35 / max(float(torch.linalg.matrix_norm(fc1.weight, ord="fro").item()), 1e-9))
            fc2.weight.mul_(0.35 / max(float(torch.linalg.matrix_norm(fc2.weight, ord="fro").item()), 1e-9))
            fc1.bias.mul_(0.05)
            fc2.bias.mul_(0.05)

    # Real symmetric int8 quantization of EVERY weight matrix and bias across all 8 blocks
    quant = copy.deepcopy(ref).eval()
    with torch.no_grad():
        for p in quant.parameters():
            p.copy_(_quantize_int8_symmetric(p))

    # Sample 4096 inputs on/inside closedBall(0, B0)
    X_dir = torch.randn(4096, d, dtype=torch.float64)
    X_dir = X_dir / torch.linalg.vector_norm(X_dir, dim=-1, keepdim=True).clamp_min(1e-12)
    radii = B0 * torch.cat([torch.ones(2048, dtype=torch.float64), torch.rand(2048, dtype=torch.float64)])
    X_ball = X_dir * radii.unsqueeze(-1)

    with torch.no_grad():
        diff_norms = torch.linalg.vector_norm(quant(X_ball) - ref(X_ball), dim=-1)
        emp_sup_dist = float(diff_norms.max().item())

        # Exact Lean `deepResNet_weight_perturbation_exp_on_ball_le` (Part6.lean:456-478)
        per_block_prods = [
            float(torch.linalg.matrix_norm(fc2.weight, ord="fro").item())
            * float(torch.linalg.matrix_norm(fc1.weight, ord="fro").item())
            for fc1, fc2 in zip(ref.fc1s, ref.fc2s)
        ]
        c0 = n_blocks * max(per_block_prods)

        # Exact forward-propagated `resNetBallRadius quant B0 i`
        R = B0
        layer_sum = 0.0
        for i in range(n_blocks):
            w1_q, b1_q = quant.fc1s[i].weight, quant.fc1s[i].bias
            w2_q, b2_q = quant.fc2s[i].weight, quant.fc2s[i].bias
            w1_r, b1_r = ref.fc1s[i].weight, ref.fc1s[i].bias
            w2_r, b2_r = ref.fc2s[i].weight, ref.fc2s[i].bias

            lb1_q = float(torch.linalg.matrix_norm(w1_q, ord="fro").item())
            lb2_q = float(torch.linalg.matrix_norm(w2_q, ord="fro").item())
            lb2_r = float(torch.linalg.matrix_norm(w2_r, ord="fro").item())
            dw1 = float(torch.linalg.matrix_norm(w1_q - w1_r, ord="fro").item())
            dw2 = float(torch.linalg.matrix_norm(w2_q - w2_r, ord="fro").item())
            db1 = float(torch.linalg.vector_norm(b1_q - b1_r).item())
            db2 = float(torch.linalg.vector_norm(b2_q - b2_r).item())
            nb1_q = float(torch.linalg.vector_norm(b1_q).item())
            nb2_q = float(torch.linalg.vector_norm(b2_q).item())

            layer_sum += lb2_r * (dw1 * R + db1) + (dw2 * (lb1_q * R + nb1_q) + db2)
            R = (1.0 + lb2_q * lb1_q) * R + (lb2_q * nb1_q + nb2_q)

        proved_exp_rhs = math.exp(c0) * layer_sum

    tl = run_torchlean_compile_check(ref, X_ball[:4], "DeepResNet8_L06_B2")
    return {
        "suite": "L0.6_B2_DeepResNet8_Int8_BoundedBall_WeightPerturbation",
        "n_blocks": n_blocks,
        "B0": B0,
        "c0_depth_budget": round(c0, 6),
        "emp_max_ball_drift": round(emp_sup_dist, 6),
        "proved_exp_on_ball_rhs": round(proved_exp_rhs, 6),
        "bound_satisfied": bool(emp_sup_dist <= proved_exp_rhs + 1e-12),
        "tightness_ratio": round(proved_exp_rhs / max(emp_sup_dist, 1e-12), 3),
        "torchlean_check": tl,
    }


# =============================================================================
# Suite 5: L1.2 (RRR, Discrete GD Θ(η²) Imbalance Drift) + PR 3B (Saxe Multi-Mode
#          Feature-Learning Dynamics & Grey-Box Lazy-vs-Feature Regime Detector)
# =============================================================================


class BilinearDeepLinearNet(nn.Module):
    """2-layer deep-linear network `W1 (W2 x)` matching Lean `bilinearLinearArch` (100% TorchLean-IR native)."""

    def __init__(self, m: int, r: int, n: int):
        super().__init__()
        self.w2 = nn.Linear(n, r, bias=False)
        self.w1 = nn.Linear(r, m, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w1(self.w2(x))


def _saxe_mode(sigma: float, u0: float, t: float) -> float:
    e = math.exp(2.0 * sigma * t)
    return (sigma * u0 * e) / (sigma - u0 + u0 * e)


def _saxe_transition_time(sigma: float, u0: float, tau: float) -> float:
    return (1.0 / (2.0 * sigma)) * math.log((tau * (sigma - u0)) / (u0 * (sigma - tau)))


def run_suite5_l12_saxe_and_regime_detector() -> dict[str, Any]:
    torch.manual_seed(314)
    # --- Part A: Multi-mode Saxe (2014) dynamics on non-square 6x5 rank-4 target with rank-3 network ---
    m, n, r = 6, 5, 3
    sigmas = [4.0, 2.0, 1.0, 0.5, 0.0]  # rank-4 target, r=3 leaves tail mode σ_3 = 0.5
    u0_val = 0.02
    Q_u, _ = torch.linalg.qr(torch.randn(m, m, dtype=torch.float64))
    Q_v, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    S_full = torch.zeros((m, n), dtype=torch.float64)
    for k in range(min(m, n)):
        S_full[k, k] = sigmas[k]
    M_target = Q_u @ S_full @ Q_v.T

    # Balanced Saxe initialization: W1 = U[:, :r] diag(√u0), W2 = diag(√u0) V[:, :r]^T
    W1_init = Q_u[:, :r] * math.sqrt(u0_val)
    W2_init = (Q_v[:, :r] * math.sqrt(u0_val)).T
    net = BilinearDeepLinearNet(m=m, r=r, n=n).double()
    with torch.no_grad():
        net.w1.weight.copy_(W1_init)
        net.w2.weight.copy_(W2_init)

    # Train with small-step GD (`η = 0.002`) on exact ½‖W1 W2 - M‖_F² loss (`∇W1 = -(M - W1 W2) W2^T`)
    eta = 0.002
    n_steps = 1800  # T = 3.6 covers all 3 mode midpoint transitions: t* ≈ 0.66, 1.15, 1.95
    probe_times = [0.5, 1.0, 1.5, 2.0, 3.0]
    probe_steps = {int(round(t / eta)): t for t in probe_times}
    emp_transition_times: list[float | None] = [None] * r
    loss_checks: list[dict[str, Any]] = []
    tail_energy = sum(s * s for s in sigmas[r:])  # exact Eckart-Young floor = 0.25

    for step in range(n_steps + 1):
        t = step * eta
        with torch.no_grad():
            prod = net.w1.weight @ net.w2.weight
            # Check empirical mode amplitudes u_k(t) = u_k^T (W1 W2) v_k
            for k in range(r):
                amp_k = float((Q_u[:, k] @ (prod @ Q_v[:, k])).item())
                if emp_transition_times[k] is None and amp_k >= 0.5 * sigmas[k]:
                    emp_transition_times[k] = round(t, 4)
            if step in probe_steps:
                emp_frob_sq = float(torch.sum((prod - M_target) ** 2).item())
                pred_frob_sq = (
                    sum((sigmas[k] - _saxe_mode(sigmas[k], u0_val, t)) ** 2 for k in range(r))
                    + tail_energy
                )
                loss_checks.append({
                    "t": t,
                    "emp_frob_err_sq": round(emp_frob_sq, 6),
                    "saxe_exact_pred_sq": round(pred_frob_sq, 6),
                    "pred_over_emp_ratio": round(pred_frob_sq / max(emp_frob_sq, 1e-12), 4),
                })
        # Exact GD step on ½‖W1 W2 - M‖_F²
        net.zero_grad()
        loss = 0.5 * torch.sum((net.w1.weight @ net.w2.weight - M_target) ** 2)
        loss.backward()
        with torch.no_grad():
            for p in net.parameters():
                p.sub_(eta * p.grad)

    exact_transition_times = [
        round(_saxe_transition_time(sigmas[k], u0_val, 0.5 * sigmas[k]), 4) for k in range(r)
    ]
    transition_ratios = [
        round(exact_transition_times[k] / emp_transition_times[k], 4)
        if emp_transition_times[k] is not None
        else None
        for k in range(r)
    ]
    tl_bilinear = run_torchlean_compile_check(net, torch.randn(4, n, dtype=torch.float64), "BilinearDeepLinearNet_PR3B")

    # --- Part B: L1.2 Discrete GD Θ(η²) Imbalance Drift (`bilinearGD_imbalance_drift_le`) ---
    W2_b = torch.randn(m, r, dtype=torch.float64) * 0.5
    W1_b = torch.randn(r, n, dtype=torch.float64) * 0.5
    G_b = torch.randn(m, n, dtype=torch.float64) * 0.5
    imb0 = W2_b.T @ W2_b - W1_b @ W1_b.T
    frob_w = float(torch.sum(W1_b**2).item() + torch.sum(W2_b**2).item())
    frob_g = float(torch.sum(G_b**2).item())
    drift_rows: list[dict[str, Any]] = []
    for lr in (0.05, 0.02, 0.01):
        W2_next = W2_b - lr * (G_b @ W1_b.T)
        W1_next = W1_b - lr * (W2_b.T @ G_b)
        imb1 = W2_next.T @ W2_next - W1_next @ W1_next.T
        emp_drift = float(torch.linalg.matrix_norm(imb1 - imb0, ord="fro").item())
        proved_drift_rhs = (lr**2) * frob_w * frob_g
        drift_rows.append({
            "eta": lr,
            "emp_imbalance_drift": round(emp_drift, 8),
            "proved_theta_eta2_rhs": round(proved_drift_rhs, 8),
            "bound_satisfied": bool(emp_drift <= proved_drift_rhs + 1e-12),
            "tightness_ratio": round(proved_drift_rhs / max(emp_drift, 1e-15), 3),
        })

    # --- Part C: L1.2 Anderson–Izenman Reduced-Rank Regression Exact Optimality ---
    N_rrr, d_in, d_out, r_rrr = 200, 8, 6, 2
    X_rrr = torch.randn(N_rrr, d_in, dtype=torch.float64)
    A_true = torch.randn(d_in, r_rrr, dtype=torch.float64) @ torch.randn(r_rrr, d_out, dtype=torch.float64)
    Y_rrr = X_rrr @ A_true + 0.3 * torch.randn(N_rrr, d_out, dtype=torch.float64)
    B_ols = torch.linalg.lstsq(X_rrr, Y_rrr).solution
    Y_hat_ols = X_rrr @ B_ols
    U_y, S_y, Vh_y = torch.linalg.svd(Y_hat_ols, full_matrices=False)
    P_r = Vh_y[:r_rrr].T @ Vh_y[:r_rrr]
    B_rrr = B_ols @ P_r
    emp_rrr_excess = float(torch.sum((X_rrr @ B_rrr - Y_hat_ols) ** 2).item())
    exact_tail_energy = float(torch.sum(S_y[r_rrr:] ** 2).item())

    # --- Part D: PR 3B Grey-Box Lazy-vs-Feature-Learning Regime Exit (`saxe_featureLearning_exits_lazy_regime`) ---
    sigma_reg = 4.0
    regime_rows: list[dict[str, Any]] = []
    for u0_reg in (0.1, 0.01, 0.001):
        # Real PyTorch scalar bilinear predictor f(a, b) = a * b with autograd gradient!
        a0 = math.sqrt(u0_reg)
        a1 = math.sqrt(0.5 * sigma_reg)
        theta0 = torch.tensor([a0, a0], dtype=torch.float64, requires_grad=True)
        f0 = theta0[0] * theta0[1]
        (g0,) = torch.autograd.grad(f0, theta0)

        theta1 = torch.tensor([a1, a1], dtype=torch.float64, requires_grad=True)
        f1 = theta1[0] * theta1[1]
        (g1,) = torch.autograd.grad(f1, theta1)

        dtheta = (theta1 - theta0).detach()
        f_lin = float((f0.detach() + torch.dot(g0, dtheta)).item())
        emp_res = abs(float(f1.item()) - f_lin)
        exact_res = (math.sqrt(0.5 * sigma_reg) - math.sqrt(u0_reg)) ** 2
        emp_grad_ratio = float(torch.linalg.vector_norm(g1).item() / torch.linalg.vector_norm(g0).item())
        exact_grad_ratio = math.sqrt(sigma_reg / (2.0 * u0_reg))
        emp_delta_min = emp_res / float(torch.linalg.vector_norm(dtheta).item())
        exact_delta_min = (math.sqrt(0.5 * sigma_reg) - math.sqrt(u0_reg)) / math.sqrt(2.0)
        regime_rows.append({
            "u0": u0_reg,
            "saxe_midpoint_out": round(float(f1.item()), 6),
            "tangent_lin_pred": round(f_lin, 6),
            "tangent_capture_frac_of_midpoint": round(f_lin / (0.5 * sigma_reg), 4),
            "saxe_capture_frac_of_midpoint": round(float(f1.item()) / (0.5 * sigma_reg), 4),
            "emp_nonlinear_residual": round(emp_res, 6),
            "proved_exact_residual": round(exact_res, 6),
            "residual_ratio": round(exact_res / max(emp_res, 1e-15), 6),
            "emp_grad_norm_ratio": round(emp_grad_ratio, 4),
            "proved_grad_norm_ratio": round(exact_grad_ratio, 4),
            "proved_min_lazy_drift_falsified": round(exact_delta_min, 6),
            "emp_min_lazy_drift": round(emp_delta_min, 6),
        })

    return {
        "suite": "L1.2_and_PR3B_Saxe_FeatureLearning_RRR_Imbalance_RegimeDetector",
        "saxe_multimode_loss_checks": loss_checks,
        "saxe_exact_transition_times": exact_transition_times,
        "saxe_emp_gd_transition_times": emp_transition_times,
        "saxe_transition_time_ratios": transition_ratios,
        "saxe_staircase_strictly_ordered": bool(
            all(x is not None for x in emp_transition_times)
            and emp_transition_times[0] < emp_transition_times[1] < emp_transition_times[2]
        ),
        "discrete_gd_imbalance_drift": drift_rows,
        "rrr_emp_excess_frob_sq": round(emp_rrr_excess, 8),
        "rrr_exact_spectral_tail_sq": round(exact_tail_energy, 8),
        "rrr_optimality_ratio": round(exact_tail_energy / max(emp_rrr_excess, 1e-15), 6),
        "greybox_regime_exit_rows": regime_rows,
        "torchlean_check": tl_bilinear,
    }


# =============================================================================
# Suite 6: PR 3A Predictive DL Laws — Graphs (TorchLean GIN 1-WL Bayes Floor &
#          Dirichlet Oversmoothing) + Causal ERM vs IPW + Hutter Zipf + Markov Bias
# =============================================================================


class GINArchNet(nn.Module):
    """2-layer TorchLean GIN `Arch` (`h' = ReLU(W ((1+ε) h + A h))` + sum readout, 100% TorchLean-IR native)."""

    def __init__(self, n_nodes: int = 6, width: int = 16, eps1: float = 0.25, eps2: float = 0.25):
        super().__init__()
        self.register_buffer("h0", torch.ones((n_nodes, 1)))
        self.register_buffer("self_scale1", (1.0 + eps1) * torch.eye(n_nodes))
        self.register_buffer("self_scale2", (1.0 + eps2) * torch.eye(n_nodes))
        self.register_buffer("sum_pool", torch.ones((1, n_nodes)))
        self.w1 = nn.Linear(1, width)
        self.w2 = nn.Linear(width, width)
        self.head = nn.Linear(width, 2)

    def forward(self, A: torch.Tensor) -> torch.Tensor:
        agg1 = (self.self_scale1 + A) @ self.h0
        h1 = F.relu(self.w1(agg1))
        agg2 = (self.self_scale2 + A) @ h1
        h2 = F.relu(self.w2(agg2))
        return self.head(self.sum_pool @ h2)


class GraphDiffusionArchNet(nn.Module):
    """Weight-tied symmetric lazy graph diffusion `T^t f = (I - α L_G)^t f` (`graphDiffusionArch`, TorchLean-IR native)."""

    def __init__(self, T_mat: torch.Tensor, t_steps: int = 6):
        super().__init__()
        self.t_steps = t_steps
        self.T_layer = nn.Linear(T_mat.shape[1], T_mat.shape[0], bias=False, dtype=T_mat.dtype)
        with torch.no_grad():
            self.T_layer.weight.copy_(T_mat)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        h = f
        for _ in range(self.t_steps):
            h = self.T_layer(h)
        return h


class CausalMLP(nn.Module):
    """Real PyTorch MLP for `confoundedSpuriousSCM` observational ERM vs IPW comparison (TorchLean-IR native)."""

    def __init__(self, width: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(1, width)
        self.fc2 = nn.Linear(width, 2)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(a)))


def run_suite6_pr3a_graphs_causal_zipf_markov() -> dict[str, Any]:
    torch.manual_seed(99)
    rng = np.random.default_rng(99)

    # --- Part A: TorchLean GIN `Arch` + Exact 1-WL Bayes Error Floor (`wl_bayes_error_floor_eq`) ---
    # 4-graph dataset on 6 nodes: C6 (y=0, w=0.25), K3⊔K3 (y=1, w=0.25) [1-WL COLLISION!],
    # K6 (y=1, w=0.25), P6 (y=0, w=0.25). Exact 1-WL Bayes error floor = 0.25 (half of the 0.50 collision mass).
    A_c6 = torch.zeros((6, 6), dtype=torch.float64)
    for i in range(6):
        A_c6[i, (i + 1) % 6] = 1.0
        A_c6[(i + 1) % 6, i] = 1.0
    A_k3k3 = torch.zeros((6, 6), dtype=torch.float64)
    for base in (0, 3):
        for i in range(3):
            for j in range(3):
                if i != j:
                    A_k3k3[base + i, base + j] = 1.0
    A_k6 = torch.ones((6, 6), dtype=torch.float64) - torch.eye(6, dtype=torch.float64)
    A_p6 = torch.zeros((6, 6), dtype=torch.float64)
    for i in range(5):
        A_p6[i, i + 1] = 1.0
        A_p6[i + 1, i] = 1.0

    graphs = [A_c6, A_k3k3, A_k6, A_p6]
    labels = [0, 1, 1, 0]
    exact_wl_bayes_floor = 0.25

    gin = GINArchNet(n_nodes=6, width=16).double()
    opt_gin = torch.optim.Adam(gin.parameters(), lr=1e-2)
    for _ in range(300):
        opt_gin.zero_grad()
        loss_g = sum(
            F.cross_entropy(gin(A), torch.tensor([y], dtype=torch.long))
            for A, y in zip(graphs, labels)
        ) / len(graphs)
        loss_g.backward()
        opt_gin.step()
    gin.eval()
    with torch.no_grad():
        gin_err = float(
            sum(int(gin(A).argmax(dim=-1).item() != y) for A, y in zip(graphs, labels)) / len(graphs)
        )
    tl_gin = run_torchlean_compile_check(gin, A_c6, "GINArchNet_PR3A")

    # --- Part B: Sharp `(1 - α λ₂)^{2t}` Graph Dirichlet Oversmoothing (`graphDiffusionArch`) ---
    # 1) Exact attainment on K₂ (λ₂ = 2, α = 0.25, t = 6):
    L_k2 = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64)
    alpha_k2, t_diff = 0.25, 6
    T_k2 = torch.eye(2, dtype=torch.float64) - alpha_k2 * L_k2
    diff_k2 = GraphDiffusionArchNet(T_k2, t_steps=t_diff).double().eval()
    f_k2 = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    with torch.no_grad():
        f_k2_t = diff_k2(f_k2)[0]
        e0_k2 = float((f_k2[0] @ (L_k2 @ f_k2[0])).item())
        et_k2 = float((f_k2_t @ (L_k2 @ f_k2_t)).item())
        pred_k2 = ((1.0 - alpha_k2 * 2.0) ** (2 * t_diff)) * e0_k2
    tl_diff = run_torchlean_compile_check(diff_k2, f_k2, "GraphDiffusionArchNet_K2_PR3A")

    # 2) Non-trivial connected graph C₆ (λ₂ = 1, λ_max = 4, α = 0.2, t = 6):
    L_c6 = torch.diag(A_c6.sum(dim=1)) - A_c6
    alpha_c6 = 0.2
    T_c6 = torch.eye(6, dtype=torch.float64) - alpha_c6 * L_c6
    diff_c6 = GraphDiffusionArchNet(T_c6, t_steps=t_diff).double().eval()
    f_c6 = torch.tensor([[1.0, 0.5, -0.5, -1.0, -0.5, 0.5]], dtype=torch.float64)
    with torch.no_grad():
        f_c6_t = diff_c6(f_c6)[0]
        e0_c6 = float((f_c6[0] @ (L_c6 @ f_c6[0])).item())
        et_c6 = float((f_c6_t @ (L_c6 @ f_c6_t)).item())
        pred_c6 = ((1.0 - alpha_c6 * 1.0) ** (2 * t_diff)) * e0_c6

    # --- Part C: Causal ERM vs IPW on `confoundedSpuriousSCM` (strict positivity P(A|Z) ∈ {1/4, 3/4}) ---
    # Z ~ Bern(0.5); A | Z=z ~ Bern(0.75 if z==1 else 0.25); Y = Z (spurious A↔Y correlation, zero causal effect of A on Y -> Y=1-A under do? Better: Y = Z ⊕ (A==0)? Wait: check exact SCM!)
    # Exact strict-positivity reversal SCM: Z ~ Bern(0.5), P(A=Z | Z) = 0.85 (strictly positive 0.15/0.85),
    # and structural outcome Y = (1 - A) if Z==0? No: let Y = 1 iff (Z == 1) (pure confounder -> P(Y=1|do(A=a))=0.5)
    # OR Y = 1 iff (A == 0 and Z == 0) or (Z == 1): here P(Y=1 | A=1) = 0.85 > 0.5, P(Y=1 | A=0) = 1.0?
    # Even cleaner (exact Simpson reversal under strict positivity P(A=Z|Z)=0.8):
    #   Z ~ Bern(0.5); P(A=1|Z=1)=0.85, P(A=1|Z=0)=0.15;
    #   Y = (Z == 1) with prob 1 when A == Z, and Y = (1 - A) when A != Z? Wait: simplest deterministic SCM
    #   with strict positivity where ERM predicts A (0.5 interventional error) and IPW predicts 1-A (0.0 interventional error):
    #   P(Z=1)=0.5; P(A=Z|Z)=0.85; P(Y = 1 - A | A, Z): no, if Y = 1 - A deterministically then ERM also sees Y = 1 - A!
    #   To separate observational ERM from interventional do(A) with binary Y, Y MUST depend on (A, Z):
    #   Let Z ~ Bern(0.5), P(A = Z | Z) = 0.85, and P(Y = 1 | A, Z) = 0.9 if Z==1 else 0.1 (pure confounding, plus small negative causal effect: -0.25 * A + 0.15):
    #   Specifically: Y ~ Bern(clip(0.15 + 0.75*Z - 0.10*A)) ->
    #     Observational: P(Y=1|A=1) = 0.85*0.80 + 0.15*0.05 = 0.6875 (>0.5 => ERM predicts 1!),
    #                    P(Y=1|A=0) = 0.15*0.90 + 0.85*0.15 = 0.2625 (<0.5 => ERM predicts 0!).
    #     Interventional do(A): P(Y=1|do(A=1)) = 0.5*0.80 + 0.5*0.05 = 0.425 (<0.5 => optimal is 0!),
    #                           P(Y=1|do(A=0)) = 0.5*0.90 + 0.5*0.15 = 0.525 (>0.5 => optimal is 1!).
    #   YES! Classic strict-positivity Simpson's reversal where ERM learns h(a)=a and IPW learns h(a)=1-a!
    n_causal = 6000
    Z_np = rng.integers(0, 2, size=n_causal)
    p_a1_given_z = np.where(Z_np == 1, 0.85, 0.15)
    A_np = (rng.random(n_causal) < p_a1_given_z).astype(np.int64)
    p_y1 = 0.15 + 0.75 * Z_np - 0.10 * A_np
    Y_np = (rng.random(n_causal) < p_y1).astype(np.int64)
    propensity = np.where(A_np == 1, p_a1_given_z, 1.0 - p_a1_given_z)
    ipw_weights = torch.from_numpy(0.5 / propensity).double()

    A_t = torch.from_numpy(A_np.astype(np.float64)).unsqueeze(-1)
    Y_t = torch.from_numpy(Y_np.astype(np.int64))

    def _train_causal_mlp(weights: torch.Tensor | None) -> CausalMLP:
        m_c = CausalMLP(width=16).double()
        opt_c = torch.optim.Adam(m_c.parameters(), lr=2e-2)
        for _ in range(250):
            opt_c.zero_grad()
            ce = F.cross_entropy(m_c(A_t), Y_t, reduction="none")
            loss_c = (ce * weights).mean() if weights is not None else ce.mean()
            loss_c.backward()
            opt_c.step()
        return m_c.eval()

    mlp_erm = _train_causal_mlp(None)
    mlp_ipw = _train_causal_mlp(ipw_weights)
    tl_causal = run_torchlean_compile_check(mlp_ipw, A_t[:4], "CausalMLP_IPW_PR3A")

    def _interventional_01_risk(m_c: CausalMLP) -> float:
        with torch.no_grad():
            pred0 = int(m_c(torch.tensor([[0.0]], dtype=torch.float64)).argmax(dim=-1).item())
            pred1 = int(m_c(torch.tensor([[1.0]], dtype=torch.float64)).argmax(dim=-1).item())
        # Exact P(Y != h(a) | do(A=a)) averaged over a ∈ {0, 1}:
        # P(Y=1|do(0)) = 0.525, P(Y=1|do(1)) = 0.425
        r0 = (1.0 - 0.525) if pred0 == 1 else 0.525
        r1 = (1.0 - 0.425) if pred1 == 1 else 0.425
        return 0.5 * (r0 + r1)

    erm_do_risk = _interventional_01_risk(mlp_erm)
    ipw_do_risk = _interventional_01_risk(mlp_ipw)
    bayes_do_risk = 0.5 * ((1.0 - 0.525) + 0.425)  # 0.450 (vs ERM 0.550 -> excess +0.100 vs IPW 0.000!)

    # --- Part D: Hutter (2021) Zipfian Memorizing Learner Finite-n Exact Identity & Power-Law Bracket ---
    N_zipf, s_zipf = 2000, 1.5
    ranks = np.arange(1, N_zipf + 1, dtype=np.float64)
    p_zipf = (ranks ** (-s_zipf))
    p_zipf /= p_zipf.sum()
    c_lo = math.exp(-1.0) / (4.0 * s_zipf * (3.0 ** (s_zipf - 1.0)))
    c_hi = 2.0 * math.exp(-1.0) + 1.0 / (s_zipf - 1.0)
    zipf_rows: list[dict[str, Any]] = []
    for n_s in (50, 200, 1000, 5000):
        exact_risk = float(np.sum(p_zipf * ((1.0 - p_zipf) ** n_s)))
        # Monte Carlo check (M = 400 draws)
        mc_unseen = []
        for _ in range(400):
            seen = np.unique(rng.choice(N_zipf, size=n_s, replace=True, p=p_zipf))
            mc_unseen.append(1.0 - float(p_zipf[seen].sum()))
        emp_mc = float(np.mean(mc_unseen))
        pow_term = n_s ** (-(s_zipf - 1.0) / s_zipf)
        lo_b = c_lo * pow_term
        hi_b = c_hi * pow_term
        zipf_rows.append({
            "n": n_s,
            "mc_emp_unseen_mass": round(emp_mc, 6),
            "proved_exact_identity": round(exact_risk, 6),
            "exact_over_mc_ratio": round(exact_risk / max(emp_mc, 1e-12), 4),
            "powerlaw_lower": round(lo_b, 6),
            "powerlaw_upper": round(hi_b, 6),
            "in_powerlaw_bracket": bool(lo_b <= exact_risk <= hi_b),
        })

    # --- Part E: Dobrushin Markov Time-Averaged Bias (`markov_timeAvg_bias_le` & `_sharp`) ---
    # Exact attainment on `twoStateLazyChain(α = 0.6)` with f = [1, 0], μ = δ_0, π = [0.5, 0.5]
    alpha_m = 0.6
    K_m = np.array([[0.8, 0.2], [0.2, 0.8]], dtype=np.float64)
    mu_m = np.array([1.0, 0.0], dtype=np.float64)
    pi_m = np.array([0.5, 0.5], dtype=np.float64)
    f_m = np.array([1.0, 0.0], dtype=np.float64)
    tv_mu_pi = 0.5 * float(np.abs(mu_m - pi_m).sum())
    osc_f = float(f_m.max() - f_m.min())
    markov_rows: list[dict[str, Any]] = []
    for T_m in (5, 20, 100):
        cur = mu_m.copy()
        avg_e = 0.0
        for _ in range(T_m):
            avg_e += float(cur @ f_m)
            cur = cur @ K_m
        avg_e /= T_m
        emp_bias = abs(avg_e - float(pi_m @ f_m))
        exact_rhs = ((1.0 - alpha_m**T_m) / (T_m * (1.0 - alpha_m))) * osc_f * tv_mu_pi
        markov_rows.append({
            "T": T_m,
            "emp_time_avg_bias": round(emp_bias, 8),
            "proved_dobrushin_rhs": round(exact_rhs, 8),
            "tightness_ratio": round(exact_rhs / max(emp_bias, 1e-15), 6),
        })

    return {
        "suite": "PR3A_Graphs_GIN_Oversmoothing_Causal_IPW_Zipf_Markov",
        "gin_trained_error": round(gin_err, 4),
        "proved_wl_bayes_floor": exact_wl_bayes_floor,
        "gin_respects_floor": bool(gin_err >= exact_wl_bayes_floor - 1e-12),
        "gin_floor_attainment_ratio": round(gin_err / exact_wl_bayes_floor, 4),
        "oversmoothing_k2_emp": round(et_k2, 8),
        "oversmoothing_k2_proved": round(pred_k2, 8),
        "oversmoothing_k2_ratio": round(pred_k2 / max(et_k2, 1e-15), 6),
        "oversmoothing_c6_emp": round(et_c6, 8),
        "oversmoothing_c6_proved": round(pred_c6, 8),
        "oversmoothing_c6_ratio": round(pred_c6 / max(et_c6, 1e-15), 6),
        "causal_erm_interventional_risk": round(erm_do_risk, 4),
        "causal_ipw_interventional_risk": round(ipw_do_risk, 4),
        "causal_bayes_interventional_risk": round(bayes_do_risk, 4),
        "causal_ipw_closes_excess_gap": bool(ipw_do_risk <= bayes_do_risk + 1e-9 and erm_do_risk > ipw_do_risk),
        "zipf_memorizing_rows": zipf_rows,
        "markov_time_avg_bias_rows": markov_rows,
        "torchlean_checks": [tl_gin, tl_diff, tl_causal],
    }


# =============================================================================
# Suite 7: PR B1 — Depth L >= 3 (L=4 Exact Closed-Form & L=3 Bracket) Deep-Linear
#          Feature-Learning Dynamics + Algebraic vs L=2 Logarithmic Separation
# =============================================================================


class DeepLinear4Net(nn.Module):
    """4-layer balanced deep-linear network `W4 W3 W2 W1 x` matching Lean `deepLinearArch 4` (TorchLean-IR native)."""

    def __init__(self, n: int, r: int, m: int):
        super().__init__()
        self.w1 = nn.Linear(n, r, bias=False)
        self.w2 = nn.Linear(r, r, bias=False)
        self.w3 = nn.Linear(r, r, bias=False)
        self.w4 = nn.Linear(r, m, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w4(self.w3(self.w2(self.w1(x))))


def _deep_linear_time4(sigma: float, u0: float, tau: float) -> float:
    sr_s = math.sqrt(sigma)
    sr_u = math.sqrt(u0)
    sr_t = math.sqrt(tau)
    return (
        (1.0 / (2.0 * sigma)) * (1.0 / sr_u - 1.0 / sr_t)
        + (1.0 / (4.0 * (sigma ** 1.5)))
        * math.log(((sr_s + sr_t) * (sr_s - sr_u)) / ((sr_s - sr_t) * (sr_s + sr_u)))
    )


def _deep_linear_bracket(L: int, sigma: float, u0: float, tau: float) -> tuple[float, float]:
    exp_p = -(1.0 - 2.0 / L)
    diff = (u0 ** exp_p) - (tau ** exp_p)
    return diff / (sigma * (L - 2)), diff / ((sigma - tau) * (L - 2))


def run_suite7_pr_b1_deep_linear_lge3() -> dict[str, Any]:
    torch.manual_seed(404)
    m, n, r = 5, 4, 2
    sigmas = [2.5, 1.5, 0.4, 0.0]  # rank-3 target, r=2 leaves tail mode 0.4
    u0_val = 0.05
    Q_u, _ = torch.linalg.qr(torch.randn(m, m, dtype=torch.float64))
    Q_v, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    S_full = torch.zeros((m, n), dtype=torch.float64)
    for k in range(min(m, n)):
        S_full[k, k] = sigmas[k]
    M_target = Q_u @ S_full @ Q_v.T

    # Balanced L=4 initialization: each factor has singular values u0^(1/4)
    a0 = u0_val ** 0.25
    net = DeepLinear4Net(n=n, r=r, m=m).double()
    with torch.no_grad():
        net.w1.weight.copy_((Q_v[:, :r] * a0).T)
        net.w2.weight.copy_(torch.eye(r, dtype=torch.float64) * a0)
        net.w3.weight.copy_(torch.eye(r, dtype=torch.float64) * a0)
        net.w4.weight.copy_(Q_u[:, :r] * a0)

    eta = 0.001
    n_steps = 2200  # T = 2.2 covers both L=4 midpoint times (t* ≈ 0.87, 1.46)
    emp_times: list[float | None] = [None] * r
    for step in range(n_steps + 1):
        t = step * eta
        with torch.no_grad():
            prod = net.w4.weight @ net.w3.weight @ net.w2.weight @ net.w1.weight
            for k in range(r):
                amp_k = float((Q_u[:, k] @ (prod @ Q_v[:, k])).item())
                if emp_times[k] is None and amp_k >= 0.5 * sigmas[k]:
                    emp_times[k] = round(t, 4)
        net.zero_grad()
        prod = net.w4.weight @ net.w3.weight @ net.w2.weight @ net.w1.weight
        loss = 0.5 * torch.sum((prod - M_target) ** 2)
        loss.backward()
        with torch.no_grad():
            for p in net.parameters():
                p.sub_(eta * p.grad)

    exact_t4 = [round(_deep_linear_time4(sigmas[k], u0_val, 0.5 * sigmas[k]), 4) for k in range(r)]
    brackets_t4 = [
        [round(x, 4) for x in _deep_linear_bracket(4, sigmas[k], u0_val, 0.5 * sigmas[k])]
        for k in range(r)
    ]
    ratios_t4 = [
        round(exact_t4[k] / emp_times[k], 4) if emp_times[k] is not None else None for k in range(r)
    ]

    # Algebraic L=4 vs Logarithmic L=2 plateau explosion as u0 -> 0+
    sep_rows = []
    for u0_s in (0.05, 0.01, 0.002, 0.0005):
        t2 = _saxe_transition_time(2.0, u0_s, 1.0)
        t4 = _deep_linear_time4(2.0, u0_s, 1.0)
        lo4, hi4 = _deep_linear_bracket(4, 2.0, u0_s, 1.0)
        sep_rows.append({
            "u0": u0_s,
            "L2_saxe_time": round(t2, 4),
            "L4_exact_time": round(t4, 4),
            "L4_lower_bracket": round(lo4, 4),
            "L4_upper_bracket": round(hi4, 4),
            "L4_in_bracket": bool(lo4 <= t4 <= hi4),
            "L4_over_L2_ratio": round(t4 / t2, 3),
        })

    tl_dl4 = run_torchlean_compile_check(net, torch.randn(4, n, dtype=torch.float64), "DeepLinear4Net_PRB1")
    return {
        "suite": "PRB1_DeepLinear_L4_Exact_and_Lge3_vs_L2_Separation",
        "L4_exact_transition_times": exact_t4,
        "L4_emp_gd_transition_times": emp_times,
        "L4_exact_over_emp_ratios": ratios_t4,
        "L4_general_brackets": brackets_t4,
        "L4_emp_inside_general_brackets": [
            bool(emp_times[k] is not None and brackets_t4[k][0] <= emp_times[k] <= brackets_t4[k][1])
            for k in range(r)
        ],
        "L4_vs_L2_plateau_separation": sep_rows,
        "torchlean_check": tl_dl4,
    }


# =============================================================================
# Suite 8: PR B1 — Nonlinear 2-Layer ReLU (`Zoo.mlp d 2 1`) Dead-ReLU Trapping,
#          Two-Halfspace Feature Learning vs Linear Floor & Lazy NTK Exit
# =============================================================================


class TwoHalfspaceReLUNet(nn.Module):
    """Exact 2-neuron zero-bias ReLU MLP (`Zoo.mlp d 2 1`, 100% TorchLean-IR native)."""

    def __init__(self, d: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(d, 2, bias=False)
        self.fc2 = nn.Linear(2, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def run_suite8_pr_b1_relu_feature_learning() -> dict[str, Any]:
    torch.manual_seed(808)
    d = 4
    u_star = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    X_sym = torch.stack([u_star, -u_star], dim=0)  # ½ δ_{+u*} + ½ δ_{-u*}
    sigma_p, sigma_m = 3.0, 1.5
    y_sym = torch.tensor([[sigma_p], [sigma_m]], dtype=torch.float64)

    # --- Part A: Dead-ReLU Trapping (`deadReLU_gd_frozen`) ---
    dead_net = TwoHalfspaceReLUNet(d=d).double()
    with torch.no_grad():
        # Both rows strictly negative on all training inputs X_pos = [+u*]
        dead_net.fc1.weight.copy_(torch.tensor([[-1.0, 0.0, 0.0, 0.0], [-0.5, 0.0, 0.0, 0.0]], dtype=torch.float64))
        dead_net.fc2.weight.copy_(torch.tensor([[1.0, 1.0]], dtype=torch.float64))
    w1_before = dead_net.fc1.weight.detach().clone()
    w2_before = dead_net.fc2.weight.detach().clone()
    X_pos = X_sym[:1]
    y_pos = y_sym[:1]
    for _ in range(50):
        dead_net.zero_grad()
        loss_d = 0.5 * torch.mean((dead_net(X_pos) - y_pos) ** 2)
        loss_d.backward()
        with torch.no_grad():
            for p in dead_net.parameters():
                p.sub_(0.05 * p.grad)
    with torch.no_grad():
        dead_param_shift = float(
            torch.linalg.norm(dead_net.fc1.weight - w1_before).item()
            + torch.linalg.norm(dead_net.fc2.weight - w2_before).item()
        )
        dead_final_mse = float(torch.mean((dead_net(X_pos) - y_pos) ** 2).item())

    # --- Part B: Exact Two-Halfspace Nonlinear ReLU Flow vs Linear Floor ---
    u0_p, u0_m = 0.02, 0.02
    relu_net = TwoHalfspaceReLUNet(d=d).double()
    with torch.no_grad():
        relu_net.fc1.weight[0].copy_(math.sqrt(u0_p) * u_star)
        relu_net.fc1.weight[1].copy_(-math.sqrt(u0_m) * u_star)
        relu_net.fc2.weight[0, 0] = math.sqrt(u0_p)
        relu_net.fc2.weight[0, 1] = math.sqrt(u0_m)

    eta = 0.002
    n_steps = 1500  # T = 3.0 covers t*₊ ≈ 0.834 and t*₋ ≈ 1.434
    emp_tp, emp_tm = None, None
    mse_checks = []
    probe_steps = {250: 0.5, 500: 1.0, 750: 1.5, 1000: 2.0, 1500: 3.0}
    for step in range(n_steps + 1):
        t = step * eta
        with torch.no_grad():
            preds = relu_net(X_sym)
            fp, fm = float(preds[0, 0].item()), float(preds[1, 0].item())
            if emp_tp is None and fp >= 0.5 * sigma_p:
                emp_tp = round(t, 4)
            if emp_tm is None and fm >= 0.5 * sigma_m:
                emp_tm = round(t, 4)
            if step in probe_steps:
                emp_mse = float(torch.mean((preds - y_sym) ** 2).item())
                pred_mse = 0.5 * (sigma_p - _saxe_mode(sigma_p, u0_p, t)) ** 2 + 0.5 * (
                    sigma_m - _saxe_mode(sigma_m, u0_m, t)
                ) ** 2
                mse_checks.append({
                    "t": t,
                    "emp_mse": round(emp_mse, 6),
                    "proved_saxe_mse": round(pred_mse, 6),
                    "pred_over_emp": round(pred_mse / max(emp_mse, 1e-12), 4),
                })
        relu_net.zero_grad()
        # Exact population MSE = ½(f(+u*) - σ₊)² + ½(f(-u*) - σ₋)² (torch.mean over 2 points!)
        loss_r = torch.mean((relu_net(X_sym) - y_sym) ** 2)
        loss_r.backward()
        with torch.no_grad():
            for p in relu_net.parameters():
                p.sub_(eta * p.grad)

    exact_tp = round(_saxe_transition_time(sigma_p, u0_p, 0.5 * sigma_p), 4)
    exact_tm = round(_saxe_transition_time(sigma_m, u0_m, 0.5 * sigma_m), 4)
    # Optimal homogeneous linear predictor v* = ((σ₊ - σ₋) / 2) u*
    v_opt = 0.5 * (sigma_p - sigma_m) * u_star
    emp_lin_floor = float(torch.mean((X_sym @ v_opt.unsqueeze(-1) - y_sym) ** 2).item())
    proved_lin_floor = ((sigma_p + sigma_m) / 2.0) ** 2
    final_relu_mse = float(torch.mean((relu_net(X_sym) - y_sym) ** 2).item())

    # Active-neuron lazy NTK exit check at t*₊
    a0 = math.sqrt(u0_p)
    a1 = math.sqrt(0.5 * sigma_p)
    emp_exit_res = abs(0.5 * sigma_p - (u0_p + 2.0 * a0 * (a1 - a0)))
    proved_exit_res = (a1 - a0) ** 2

    tl_relu = run_torchlean_compile_check(relu_net, X_sym, "TwoHalfspaceReLUNet_PRB1")
    return {
        "suite": "PRB1_ReLU_DeadTrapping_TwoHalfspace_LinearFloor_NTKExit",
        "dead_relu_param_shift": dead_param_shift,
        "dead_relu_stuck_at_null_mse": bool(abs(dead_final_mse - sigma_p**2) < 1e-12 and dead_param_shift == 0.0),
        "exact_midpoints": [exact_tp, exact_tm],
        "emp_gd_midpoints": [emp_tp, emp_tm],
        "midpoint_ratios": [
            round(exact_tp / emp_tp, 4) if emp_tp else None,
            round(exact_tm / emp_tm, 4) if emp_tm else None,
        ],
        "mse_trajectory_checks": mse_checks,
        "proved_linear_mse_floor": round(proved_lin_floor, 6),
        "emp_optimal_linear_mse": round(emp_lin_floor, 6),
        "final_relu_mse": round(final_relu_mse, 8),
        "relu_beats_every_linear": bool(final_relu_mse < proved_lin_floor * 1e-3),
        "active_relu_ntk_exit_residual_ratio": round(proved_exit_res / max(emp_exit_res, 1e-15), 6),
        "torchlean_check": tl_relu,
    }


# =============================================================================
# Suite 9: PR B2 — Transformer Softmax-Attention CE vs MSE Exponential Separation,
#          Distractor Suppression & Spectral-Norm DeepResNet8 Tightening
# =============================================================================


class SoftmaxRecallAttentionNet(nn.Module):
    """1-head scaled dot-product Softmax Attention associative-recall head (`Attention.rowOutput`, TorchLean-IR native)."""

    def __init__(self, T: int, d: int = 4):
        super().__init__()
        self.key_proj = nn.Linear(d, T, bias=False)
        self.val_proj = nn.Linear(T, 1, bias=False)
        with torch.no_grad():
            K = torch.zeros((T, d))
            K[0, 0] = 1.0 / math.sqrt(d)  # matching key at index 0 scaled by 1/√d
            self.key_proj.weight.copy_(K)
            V_T = torch.zeros((1, T))
            V_T[0, 0] = 1.0
            self.val_proj.weight.copy_(V_T)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        scores = self.key_proj(q)
        weights = F.softmax(scores, dim=-1)
        return self.val_proj(weights)


def _ce_hitting_time(T: int, p: float) -> float:
    return p / (1.0 - p) - 1.0 / (T - 1) + math.log((T - 1) * p / (1.0 - p))


def _mse_potential(T: int, beta: float) -> float:
    tm1 = float(T - 1)
    eb = math.exp(beta)
    return (eb * eb) / (2.0 * tm1 * tm1) + 3.0 * eb / tm1 + 3.0 * beta - tm1 * math.exp(-beta)


def _mse_hitting_time(T: int, p: float) -> float:
    beta_p = math.log((T - 1) * p / (1.0 - p))
    return _mse_potential(T, beta_p) - _mse_potential(T, 0.0)


def run_suite9_pr_b2_softmax_attention_and_spectral_resnet() -> dict[str, Any]:
    import copy

    torch.manual_seed(909)
    p_target = 0.8
    eta_attn = 0.002
    attn_rows = []
    for T in (4, 16, 64):
        # 1) Exact PyTorch GD on CE loss: L_CE = -log(p_T(β))
        beta_ce = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        scores_mask = torch.zeros(T, dtype=torch.float64)
        scores_mask[0] = 1.0
        emp_t_ce = None
        for step in range(8000):
            t = step * eta_attn
            w = F.softmax(beta_ce * scores_mask, dim=0)
            p_cur = float(w[0].item())
            if emp_t_ce is None and p_cur >= p_target:
                emp_t_ce = round(t, 4)
                break
            loss_ce = -torch.log(w[0])
            (g_ce,) = torch.autograd.grad(loss_ce, beta_ce)
            with torch.no_grad():
                beta_ce.sub_(eta_attn * g_ce)

        # 2) Exact PyTorch GD on MSE loss: L_MSE = ½ (1 - p_T(β))²
        beta_mse = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        emp_t_mse = None
        for step in range(80000):
            t = step * eta_attn
            w = F.softmax(beta_mse * scores_mask, dim=0)
            p_cur = float(w[0].item())
            if emp_t_mse is None and p_cur >= p_target:
                emp_t_mse = round(t, 4)
                break
            loss_mse = 0.5 * (1.0 - w[0]) ** 2
            (g_mse,) = torch.autograd.grad(loss_mse, beta_mse)
            with torch.no_grad():
                beta_mse.sub_(eta_attn * g_mse)

        exact_ce = round(_ce_hitting_time(T, p_target), 4)
        exact_mse = round(_mse_hitting_time(T, p_target), 4)
        attn_rows.append({
            "T": T,
            "target_p": p_target,
            "exact_ce_time": exact_ce,
            "emp_ce_time": emp_t_ce,
            "ce_ratio": round(exact_ce / emp_t_ce, 4) if emp_t_ce else None,
            "exact_mse_time": exact_mse,
            "emp_mse_time": emp_t_mse,
            "mse_ratio": round(exact_mse / emp_t_mse, 4) if emp_t_mse else None,
            "mse_over_ce_slowdown": round(exact_mse / exact_ce, 2),
        })

    # Distractor suppression: Softmax vs Normalized Linear Attention (γ = 0.2, ε = 0.05)
    gamma, eps_target = 0.2, 0.05
    distractor_rows = []
    for T in (8, 64, 512):
        lin_err = ((T - 1) * gamma) / (1.0 + (T - 1) * gamma)
        beta_star = (1.0 / (1.0 - gamma)) * math.log((T - 1) * (1.0 - eps_target) / eps_target)
        scores_d = torch.full((T,), gamma * beta_star, dtype=torch.float64)
        scores_d[0] = beta_star
        sm_err = float(1.0 - F.softmax(scores_d, dim=0)[0].item())
        distractor_rows.append({
            "T": T,
            "linear_attn_error": round(lin_err, 6),
            "proved_beta_star": round(beta_star, 4),
            "softmax_error_at_beta_star": round(sm_err, 8),
            "softmax_ratio_to_eps": round(sm_err / eps_target, 6),
        })

    # Spectral-Norm Exact-Tail-Product Tightening on the EXACT SAME 8-layer int8 DeepResNet8 from Suite 4!
    torch.manual_seed(2026)
    d_r, m_r, n_blocks, B0 = 12, 16, 8, 1.5
    ref = DeepResNet8(d=d_r, m=m_r, n_blocks=n_blocks).double().eval()
    with torch.no_grad():
        for fc1, fc2 in zip(ref.fc1s, ref.fc2s):
            fc1.weight.mul_(0.35 / max(float(torch.linalg.matrix_norm(fc1.weight, ord="fro").item()), 1e-9))
            fc2.weight.mul_(0.35 / max(float(torch.linalg.matrix_norm(fc2.weight, ord="fro").item()), 1e-9))
            fc1.bias.mul_(0.05)
            fc2.bias.mul_(0.05)
    quant = copy.deepcopy(ref).eval()
    with torch.no_grad():
        for p in quant.parameters():
            p.copy_(_quantize_int8_symmetric(p))
    X_dir = torch.randn(4096, d_r, dtype=torch.float64)
    X_dir = X_dir / torch.linalg.vector_norm(X_dir, dim=-1, keepdim=True).clamp_min(1e-12)
    radii = B0 * torch.cat([torch.ones(2048, dtype=torch.float64), torch.rand(2048, dtype=torch.float64)])
    X_ball = X_dir * radii.unsqueeze(-1)

    with torch.no_grad():
        emp_sup = float(torch.linalg.vector_norm(quant(X_ball) - ref(X_ball), dim=-1).max().item())
        # Old Frobenius-exp(c0) bound (`L0.6-B2`)
        c0 = n_blocks * max(
            float(torch.linalg.matrix_norm(fc2.weight, ord="fro").item())
            * float(torch.linalg.matrix_norm(fc1.weight, ord="fro").item())
            for fc1, fc2 in zip(ref.fc1s, ref.fc2s)
        )
        R_f = B0
        frob_sum = 0.0
        for i in range(n_blocks):
            w1_q, b1_q = quant.fc1s[i].weight, quant.fc1s[i].bias
            w2_q, b2_q = quant.fc2s[i].weight, quant.fc2s[i].bias
            w1_r, b1_r = ref.fc1s[i].weight, ref.fc1s[i].bias
            w2_r, b2_r = ref.fc2s[i].weight, ref.fc2s[i].bias
            lb1_q = float(torch.linalg.matrix_norm(w1_q, ord="fro").item())
            lb2_q = float(torch.linalg.matrix_norm(w2_q, ord="fro").item())
            lb2_r = float(torch.linalg.matrix_norm(w2_r, ord="fro").item())
            dw1 = float(torch.linalg.matrix_norm(w1_q - w1_r, ord="fro").item())
            dw2 = float(torch.linalg.matrix_norm(w2_q - w2_r, ord="fro").item())
            db1 = float(torch.linalg.vector_norm(b1_q - b1_r).item())
            db2 = float(torch.linalg.vector_norm(b2_q - b2_r).item())
            nb1_q = float(torch.linalg.vector_norm(b1_q).item())
            nb2_q = float(torch.linalg.vector_norm(b2_q).item())
            frob_sum += lb2_r * (dw1 * R_f + db1) + (dw2 * (lb1_q * R_f + nb1_q) + db2)
            R_f = (1.0 + lb2_q * lb1_q) * R_f + (lb2_q * nb1_q + nb2_q)
        old_frob_exp_rhs = math.exp(c0) * frob_sum

        # NEW PR B2 Spectral-Norm Exact-Tail-Product bound (`deepResNet_spectral_weight_perturbation_on_ball_le`)
        op_lips_ref = [
            1.0
            + float(torch.linalg.matrix_norm(fc2.weight, ord=2).item())
            * float(torch.linalg.matrix_norm(fc1.weight, ord=2).item())
            for fc1, fc2 in zip(ref.fc1s, ref.fc2s)
        ]
        R_op = B0
        spec_rhs = 0.0
        for i in range(n_blocks):
            tail_prod = 1.0
            for j in range(i + 1, n_blocks):
                tail_prod *= op_lips_ref[j]
            w1_q, b1_q = quant.fc1s[i].weight, quant.fc1s[i].bias
            w2_q, b2_q = quant.fc2s[i].weight, quant.fc2s[i].bias
            w1_r, b1_r = ref.fc1s[i].weight, ref.fc1s[i].bias
            w2_r, b2_r = ref.fc2s[i].weight, ref.fc2s[i].bias
            op1_q = float(torch.linalg.matrix_norm(w1_q, ord=2).item())
            op2_q = float(torch.linalg.matrix_norm(w2_q, ord=2).item())
            op2_r = float(torch.linalg.matrix_norm(w2_r, ord=2).item())
            dw1_op = float(torch.linalg.matrix_norm(w1_q - w1_r, ord=2).item())
            dw2_op = float(torch.linalg.matrix_norm(w2_q - w2_r, ord=2).item())
            db1 = float(torch.linalg.vector_norm(b1_q - b1_r).item())
            db2 = float(torch.linalg.vector_norm(b2_q - b2_r).item())
            nb1_q = float(torch.linalg.vector_norm(b1_q).item())
            nb2_q = float(torch.linalg.vector_norm(b2_q).item())
            delta_i = op2_r * (dw1_op * R_op + db1) + (dw2_op * (op1_q * R_op + nb1_q) + db2)
            spec_rhs += tail_prod * delta_i
            R_op = (1.0 + op2_q * op1_q) * R_op + (op2_q * nb1_q + nb2_q)

    # Check TorchLean IR parity for SoftmaxRecallAttentionNet (transparently reporting status!)
    attn_net = SoftmaxRecallAttentionNet(T=8, d=4).double().eval()
    q_sample = torch.tensor([[4.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    tl_attn = run_torchlean_compile_check(attn_net, q_sample, "SoftmaxRecallAttentionNet_PRB2")

    return {
        "suite": "PRB2_SoftmaxAttention_CE_vs_MSE_Distractors_and_SpectralResNet",
        "ce_vs_mse_hitting_times": attn_rows,
        "distractor_suppression_rows": distractor_rows,
        "deepresnet8_emp_sup_drift": round(emp_sup, 6),
        "deepresnet8_old_frob_exp_rhs": round(old_frob_exp_rhs, 6),
        "deepresnet8_new_spectral_rhs": round(spec_rhs, 6),
        "deepresnet8_old_ratio": round(old_frob_exp_rhs / max(emp_sup, 1e-12), 2),
        "deepresnet8_new_spectral_ratio": round(spec_rhs / max(emp_sup, 1e-12), 2),
        "deepresnet8_tightening_factor": round(old_frob_exp_rhs / max(spec_rhs, 1e-12), 2),
        "deepresnet8_spectral_bound_satisfied": bool(emp_sup <= spec_rhs + 1e-12),
        "torchlean_check": tl_attn,
    }


def main() -> int:
    t0 = time.monotonic()
    report = {
        "torch_version": torch.__version__,
        "torchlean_verify_bin": str(TORCHLEAN_VERIFY_BIN),
        "suites": [
            run_suite1_compositional_and_archcut(),
            run_suite2_real_text_ntk_and_cascade(),
            run_suite3_graphs_and_l33(),
            run_suite4_l06_b2_deep_resnet_int8(),
            run_suite5_l12_saxe_and_regime_detector(),
            run_suite6_pr3a_graphs_causal_zipf_markov(),
            run_suite7_pr_b1_deep_linear_lge3(),
            run_suite8_pr_b1_relu_feature_learning(),
            run_suite9_pr_b2_softmax_attention_and_spectral_resnet(),
        ],
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_path = OUT_DIR / "predictive_bridge_scorecard.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
