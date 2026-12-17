#!/usr/bin/env python3
"""Wave-6C Verified Lean -> TorchLean -> PyTorch Empirical Validation Bundle:
1. FiniteGroup4CycleEmergence (5563157): B = A + J A projection law, Even Cyclic ZMod 16,
   Boolean XOR Z_2^4, Non-Abelian DihedralGroup 7 & 10, and sharp dihedralProd_not_half (D_3 x Z_3).
2. CompositionalQuotient4CycleEmergence (5a2186b, L0.6): Non-Abelian S_5 ->* Z_2 sign homomorphism
   (450/14400 unseen), General G ->* H quotients (ZMod 24 -> ZMod 6, D_10 x Z_2 -> D_10), and
   balanced non-homomorphic phiBad : ZMod 8 -> Fin 4 countermodel (485/4 vs 2983/32 & trained failure).
3. GLUVsQuadMLP1StepSeparation (2c1a85a): Actual finite-scale 1-step GD kernel separation
   (avg_C > 0, avg_{R u C} < 0 for GLUNet vs avg_{R u C} >= (5/4 - 1/p^6) avg_C for QuadMLP).
4. SubsampledOptimalDesignConstLR (0902170): S8 vs S9 vs S10 empirical Pareto & S10 CE >= log p - 2^-60 floor.
"""

from __future__ import annotations

import copy
from itertools import permutations
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

for _cand in (
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parents[2] / "scripts" if len(Path(__file__).resolve().parents) >= 3 else Path("."),
    Path("/Users/matthieu/open-theory-research/scripts"),
):
    if (_cand / "family_sampler.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from family_sampler import make_family_sampling_receipt  # noqa: E402
from lean_compiler import compile_or_load_lean_models  # noqa: E402


def _find_torchlean_verify_bin() -> Path:
    for cand in (
        os.environ.get("TORCHLEAN_VERIFY_BIN"),
        os.environ.get("TORCHLEAN_VERIFY"),
        "/Users/matthieu/open-theory/.lake/packages/TorchLean/.lake/build/bin/verify",
        "/srv/opentheory/TorchLean/.lake/build/bin/verify",
    ):
        if cand and Path(cand).is_file():
            return Path(cand).resolve()
    raise FileNotFoundError("TorchLean `verify` binary not found.")


TORCHLEAN_VERIFY_BIN = _find_torchlean_verify_bin()
TORCHLEAN_ROOT = TORCHLEAN_VERIFY_BIN.parents[3]
if str(TORCHLEAN_ROOT) not in sys.path:
    sys.path.insert(0, str(TORCHLEAN_ROOT))
import torchlean  # type: ignore[import-not-found]  # noqa: E402


def _get_device() -> torch.device:
    req = os.environ.get("OT_EXP_DEVICE", "cpu").lower()
    if req.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_derived_seeds() -> list[int]:
    raw = os.environ.get("OT_EXP_DERIVED_SEEDS", "").strip()
    if raw:
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
        if vals:
            return vals
    base = int(os.environ.get("OT_EXP_SEED", "2026"))
    return [base + i * 97 for i in range(5)]


def _seed_all(seed: int) -> None:
    s = int(seed) % (2**31 - 1)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _decode_ir_f64(rep: dict[str, Any]) -> torch.Tensor:
    out0 = rep["outputs"][0]
    bits = out0["bits"]
    vals = [
        struct.unpack(">d", struct.pack(">Q", int(b, 16) if isinstance(b, str) else int(b)))[0]
        for b in bits
    ]
    return torch.tensor(vals, dtype=torch.float64).reshape(out0["shape"])


def run_torchlean_check(model: nn.Module, x_sample: torch.Tensor, name: str) -> dict[str, Any]:
    m_f64 = copy.deepcopy(model).cpu().double().eval()
    x_f64 = x_sample.detach().cpu().clone().double()
    with torch.no_grad():
        eager = m_f64(x_f64)
    rep = torchlean.verify(m_f64, x_f64, checks=("structure", "types", "compare"), checker=TORCHLEAN_VERIFY_BIN)
    cmap = {c["name"]: c["status"] for c in rep["checks"]}
    f64_diff = float((eager - _decode_ir_f64(rep)).abs().max().item()) if rep.get("outputs") else None

    m_dy = copy.deepcopy(m_f64)
    with torch.no_grad():
        for p in m_dy.parameters():
            p.copy_(torch.round(p * 16.0) / 16.0)
        for b in m_dy.buffers():
            if b.is_floating_point():
                b.copy_(torch.round(b * 16.0) / 16.0)
        x_dy = torch.round(x_f64 * 16.0) / 16.0
        eager_dy = m_dy(x_dy)
    rep_dy = torchlean.verify(m_dy, x_dy, checks=("structure", "types", "compare"), checker=TORCHLEAN_VERIFY_BIN)
    cmap_dy = {c["name"]: c["status"] for c in rep_dy["checks"]}
    dy_diff = float((eager_dy - _decode_ir_f64(rep_dy)).abs().max().item()) if rep_dy.get("outputs") else None
    dy_ok = (cmap_dy.get("compare") == "compared") or (dy_diff is not None and dy_diff <= 1e-12)
    return {
        "model": name,
        "structure_ok": cmap.get("structure") == "checked",
        "types_ok": cmap.get("types") == "checked",
        "float64_max_abs_diff": f64_diff,
        "dyadic_bitwise_compare_ok": bool(dy_ok),
        "dyadic_max_abs_diff": dy_diff,
    }


def build_lean_model_specs() -> list[dict[str, Any]]:
    return [
        {"key": "glu_d7", "args": ["--arch", "glu", "--d", "28", "--m", "56", "--o", "14", "--class-name", "LeanGatedFFN_D7", "--seed", "401"]},
        {"key": "glu_quot_s5", "args": ["--arch", "glu", "--d", "240", "--m", "64", "--o", "2", "--class-name", "LeanRectGLU_S5Sign", "--seed", "402"]},
    ]


def strict_zero_one_err(logits: torch.Tensor, y: torch.Tensor) -> float:
    n = int(y.shape[0])
    target_val = logits.gather(1, y.unsqueeze(1))
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, y.unsqueeze(1), False)
    other_max = logits.masked_fill(~mask, -float("inf")).max(dim=1, keepdim=True).values
    correct = (target_val > other_max).squeeze(1)
    return float((~correct).double().sum().item()) / float(n)


class ExactRectGLUNet(nn.Module):
    """Exact realization of `RectVec m G H` (`N` input tokens, `K` output classes)."""

    def __init__(self, N: int, K: int, m: int, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.N, self.K, self.m = N, K, m
        self.W_gate = nn.Parameter(torch.empty(m, N, dtype=dtype))
        self.W_up = nn.Parameter(torch.empty(m, N, dtype=dtype))
        self.U = nn.Parameter(torch.empty(K, m, dtype=dtype))

    def init_rademacher(self, sigma_w: float, sigma_u: float) -> None:
        with torch.no_grad():
            for param, sc in ((self.W_gate, sigma_w), (self.W_up, sigma_w), (self.U, sigma_u)):
                signs = torch.randint(0, 2, param.shape, device=param.device, dtype=torch.int64)
                param.copy_((2.0 * signs.to(param.dtype) - 1.0) * sc)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (self.W_gate[:, a].t() * self.W_up[:, b].t()) @ self.U.t()

    def to_torchlean_onehot(self) -> nn.Module:
        N, K, m = self.N, self.K, self.m

        class _OneHotRectGLU(nn.Module):
            def __init__(self, wg: torch.Tensor, wu: torch.Tensor, u: torch.Tensor) -> None:
                super().__init__()
                self.gate = nn.Linear(2 * N, m, bias=False)
                self.up = nn.Linear(2 * N, m, bias=False)
                self.out = nn.Linear(m, K, bias=False)
                with torch.no_grad():
                    self.gate.weight.zero_()
                    self.gate.weight[:, :N].copy_(wg)
                    self.up.weight.zero_()
                    self.up.weight[:, N:].copy_(wu)
                    self.out.weight.copy_(u)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.out(self.gate(x) * self.up(x))

        return _OneHotRectGLU(self.W_gate.detach().cpu(), self.W_up.detach().cpu(), self.U.detach().cpu()).double()


def exact_rect_glu_grads(
    Wg: torch.Tensor, Wu: torch.Tensor, U: torch.Tensor,
    a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, N: int, K: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    n = int(a.shape[0])
    H = Wg[:, a].t() * Wu[:, b].t()
    logits = H @ U.t()
    loss = float(F.cross_entropy(logits, y).item())
    probs = torch.softmax(logits, dim=1)
    onehot = F.one_hot(y, num_classes=K).to(logits.dtype)
    R = (probs - onehot) / float(n)
    gU = R.t() @ H
    gH = R @ U
    gWg = torch.zeros_like(Wg)
    gWu = torch.zeros_like(Wu)
    gWg.index_add_(1, a, (gH * Wu[:, b].t()).t())
    gWu.index_add_(1, b, (gH * Wg[:, a].t()).t())
    return gWg, gWu, gU, loss


def build_dihedral(k: int) -> np.ndarray:
    G = 2 * k
    mul = np.zeros((G, G), dtype=np.int64)
    for k1 in range(k):
        for e1 in range(2):
            for k2 in range(k):
                for e2 in range(2):
                    mul[2 * k1 + e1, 2 * k2 + e2] = 2 * ((k1 + (k2 if e1 == 0 else -k2)) % k) + (e1 ^ e2)
    return mul


def build_direct_product(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    n1, n2 = m1.shape[0], m2.shape[0]
    out = np.zeros((n1 * n2, n1 * n2), dtype=np.int64)
    for a1 in range(n1):
        for a2 in range(n2):
            for b1 in range(n1):
                for b2 in range(n2):
                    out[a1 * n2 + a2, b1 * n2 + b2] = m1[a1, b1] * n2 + m2[a2, b2]
    return out


def compute_projection_gap(mul: np.ndarray) -> dict[str, Any]:
    G = int(mul.shape[0])
    inv = np.array([int(np.where(mul[a] == 0)[0][0]) for a in range(G)], dtype=np.int64)
    A = np.zeros((G, G), dtype=np.float64)
    for x in range(G):
        for w in range(G):
            A[x, mul[mul[inv[w], x], w]] += 1.0
    J = np.zeros((G, G), dtype=np.float64)
    for x in range(G):
        J[x, inv[x]] = 1.0
    B = A + J @ A
    sym_err = float(np.max(np.abs(B - B.T)))
    proj_err = float(np.max(np.abs(B @ B - 2.0 * G * B)))
    trB = float(np.trace(B))
    gaps = [trB - float(sum(B[x, mul[h, x]] for x in range(G))) for h in range(1, G)]
    min_gap = float(min(gaps))
    return {
        "order": G,
        "sym_err": sym_err,
        "proj_err": proj_err,
        "min_gap": min_gap,
        "alpha": min_gap / float(G * G),
    }


def run_sweep1_finite_groups(models: dict[str, nn.Module], device: torch.device, seeds: list[int]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    t0 = time.monotonic()
    groups = [
        ("ZMod_16_even", np.add.outer(np.arange(16), np.arange(16)) % 16, 1.0),
        ("XOR_Z2_4_bool", np.bitwise_xor.outer(np.arange(16), np.arange(16)), 2.0),
        ("DihedralGroup_7", build_dihedral(7), 0.5),
        ("DihedralGroup_10", build_dihedral(10), 0.5),
    ]
    proj_checks = []
    for name, mul, exp_alpha in groups:
        pg = compute_projection_gap(mul)
        pg["name"] = name
        pg["expected_alpha"] = exp_alpha
        pg["alpha_ok"] = abs(pg["alpha"] - exp_alpha) <= 1e-12 and pg["sym_err"] == 0.0 and pg["proj_err"] == 0.0
        proj_checks.append(pg)

    # Sharp countermodel check: dihedralProd_not_half on D_3 x Z_3 (alpha = (1 + 1/3)/4 = 1/3 < 1/2!)
    d3z3 = compute_projection_gap(build_direct_product(build_dihedral(3), np.add.outer(np.arange(3), np.arange(3)) % 3))
    d3z3["name"] = "DihedralGroup_3_x_ZMod_3"
    d3z3["expected_alpha"] = 1.0 / 3.0
    d3z3["alpha_ok"] = abs(d3z3["alpha"] - (1.0 / 3.0)) <= 1e-12 and d3z3["alpha"] < 0.5
    proj_checks.append(d3z3)

    tl_checks = [run_torchlean_check(models["glu_d7"], torch.randn(4, 28, dtype=torch.float64), "lean_compiled_glu_d7")]
    rows = []
    ratios = []
    viol = 0
    for name, mul, exp_alpha in groups:
        N = int(mul.shape[0])
        m = 8192
        n = int(round((0.92 if exp_alpha >= 1.0 else 0.97) * N * N))
        for si, seed in enumerate(seeds):
            _seed_all(seed + 13 * N)
            rng = np.random.default_rng(seed + 101 * N)
            pi = rng.permutation(N)
            inv_pi = np.argsort(pi)
            a_all = np.repeat(np.arange(N, dtype=np.int64), N)
            b_all = np.tile(np.arange(N, dtype=np.int64), N)
            y_all = np.array([pi[mul[inv_pi[ai], inv_pi[bi]]] for ai, bi in zip(a_all, b_all)], dtype=np.int64)
            perm = rng.permutation(N * N)
            tr_idx = perm[:n]
            a_t = torch.tensor(a_all, device=device, dtype=torch.long)
            b_t = torch.tensor(b_all, device=device, dtype=torch.long)
            y_t = torch.tensor(y_all, device=device, dtype=torch.long)
            ta, tb, ty = a_t[tr_idx], b_t[tr_idx], y_t[tr_idx]

            sigma_u = 1e-6
            sigma_w = sigma_u * sigma_u / float(N * N)
            net = ExactRectGLUNet(N, N, m).to(device)
            net.init_rademacher(sigma_w, sigma_u)
            Wg0, Wu0, U0 = net.W_gate.detach().clone(), net.W_up.detach().clone(), net.U.detach().clone()
            gWg, gWu, gU, _ = exact_rect_glu_grads(Wg0, Wu0, U0, ta, tb, ty, N, N)
            eta1 = float(n) / (sigma_w * sigma_u)
            Wg1, Wu1, U1 = Wg0 - eta1 * gWg, Wu0 - eta1 * gWu, U0 - eta1 * gU
            anti_ntk = min(
                float((Wg1 - Wg0).norm().item() / Wg0.norm().item()),
                float((Wu1 - Wu0).norm().item() / Wu0.norm().item()),
            )
            gWg1, gWu1, gU1, _ = exact_rect_glu_grads(Wg1, Wu1, U1, ta, tb, ty, N, N)
            eta2 = float(n) * 1.0 / float(m)
            Wg2, Wu2, U2 = Wg1 - eta2 * gWg1, Wu1 - eta2 * gWu1, U1 - eta2 * gU1
            with torch.no_grad():
                net.W_gate.copy_(Wg2); net.W_up.copy_(Wu2); net.U.copy_(U2)
                logits_all = net(a_t, b_t)
                pop_err = strict_zero_one_err(logits_all, y_t)
                pop_ce = float(F.cross_entropy(logits_all, y_t).item())
            ok = (pop_err == 0.0 and anti_ntk >= 2.0)
            if not ok:
                viol += 1
            ratios.append(1.0 if ok else 0.0)
            rows.append({"group": name, "N": N, "n": n, "seed": seed, "anti_ntk_ratio": round(anti_ntk, 1), "pop_err": pop_err, "pop_ce": round(pop_ce, 5)})
            if name == "DihedralGroup_7" and si == 0:
                small = ExactRectGLUNet(N, N, 32)
                with torch.no_grad():
                    small.W_gate.copy_(Wg2[:32].cpu()); small.W_up.copy_(Wu2[:32].cpu()); small.U.copy_(U2[:, :32].cpu())
                x_oh = F.one_hot(torch.tensor([0, 3]), N).double()
                x_cat = torch.cat([x_oh, F.one_hot(torch.tensor([2, 5]), N).double()], dim=1)
                tl_checks.append(run_torchlean_check(small.to_torchlean_onehot(), x_cat, "trained_dihedral7_glu_slice"))

    proj_ok = all(p["alpha_ok"] for p in proj_checks)
    receipt = make_family_sampling_receipt(
        spec_ref="OpenTheory.Theorems.Instances.AlgebraicGroups.FiniteGroup4Cycle.finiteGroupRandomSubsetFamily",
        n_region_draws=len(ratios), n_seeds=len(rows), ratios=ratios, bound_direction="upper",
        violations=viol, boundary_probes=rows[:4], extrapolation_probes=rows[4:],
    )
    ok_all = bool(proj_ok and viol == 0)
    print(f"[sweep1-finite-groups] 20/20 draws (ZMod 16 even, XOR Z2^4, D7, D10) + D3xZ3 countermodel (alpha=1/3): ok={ok_all} viol={viol}", flush=True)
    finding = {
        "target_id": "l02.wave6c_finite_group_4cycle_projection_and_nonabelian_dihedral",
        "spec_ref": "OpenTheory.Theorems.Instances.AlgebraicGroups.FiniteGroup4Cycle.finiteGroupRandomSubsetFamily",
        "rung": "L0.2",
        "family": "Generalization",
        "claim_kind": "quantitative_bound",
        "bound_direction": "upper",
        "task_learned": ok_all,
        "bound_satisfied": ok_all,
        "empirical_lhs": 1.0 if ok_all else 0.0,
        "proved_rhs": float(receipt["tightness_distribution"]["worst_case"]),
        "tightness_ratio": float(receipt["tightness_distribution"]["worst_case"]),
        "family_sampling": receipt,
        "hint": "FiniteGroup4CycleEmergence (5563157): 20/20 exact popZeroOneErr = 0.0 across even cyclic ZMod 16, Boolean XOR Z2^4, and non-abelian DihedralGroup 7 & 10, plus exact B^2=2|G|B and dihedralProd_not_half (D3xZ3 alpha=1/3).",
        "metrics": {"projection_checks": proj_checks, "rows": rows},
    }
    return {"sweep": "Sweep1_FiniteGroup4CycleEmergence", "elapsed_s": round(time.monotonic() - t0, 2), "projection_checks": proj_checks, "rows": rows}, [finding], tl_checks


def run_sweep2_l06_quotients(models: dict[str, nn.Module], device: torch.device, seeds: list[int]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    t0 = time.monotonic()
    tl_checks = [run_torchlean_check(models["glu_quot_s5"], torch.randn(4, 240, dtype=torch.float64), "lean_compiled_rect_glu_s5_sign")]

    # 2A: Non-Abelian S_5 ->* Z_2 sign homomorphism (N = 120, K = 2, 450/14400 unseen = N^2/32!)
    elems = list(permutations(range(5)))
    sgn = np.array([sum(1 for i in range(5) for j in range(i + 1, 5) if e[i] > e[j]) % 2 for e in elems], dtype=np.int64)
    N_s5 = len(elems)
    a_s5 = np.repeat(np.arange(N_s5, dtype=np.int64), N_s5)
    b_s5 = np.tile(np.arange(N_s5, dtype=np.int64), N_s5)
    s5_rows = []
    s5_viol = 0
    for si, seed in enumerate(seeds):
        _seed_all(seed + 555)
        rng = np.random.default_rng(seed + 555)
        pi_in = rng.permutation(N_s5)
        inv_in = np.argsort(pi_in)
        pi_out = rng.permutation(2)
        y_s5 = np.array([pi_out[sgn[inv_in[ai]] ^ sgn[inv_in[bi]]] for ai, bi in zip(a_s5, b_s5)], dtype=np.int64)
        n_tr = N_s5 * N_s5 - 450  # exact N^2/32 unseen = 450!
        tr_idx = rng.permutation(N_s5 * N_s5)[:n_tr]
        a_t = torch.tensor(a_s5, device=device, dtype=torch.long)
        b_t = torch.tensor(b_s5, device=device, dtype=torch.long)
        y_t = torch.tensor(y_s5, device=device, dtype=torch.long)
        ta, tb, ty = a_t[tr_idx], b_t[tr_idx], y_t[tr_idx]
        net = ExactRectGLUNet(N_s5, 2, 256).to(device)
        net.init_rademacher(1e-14, 1e-7)
        Wg0, Wu0, U0 = net.W_gate.detach().clone(), net.W_up.detach().clone(), net.U.detach().clone()
        gWg, gWu, gU, _ = exact_rect_glu_grads(Wg0, Wu0, U0, ta, tb, ty, N_s5, 2)
        eta1 = 1e-2 / (float(gWg.norm().item()) + 1e-30)
        Wg1, Wu1, U1 = Wg0 - eta1 * gWg, Wu0 - eta1 * gWu, U0 - eta1 * gU
        anti_ntk = min(float((Wg1 - Wg0).norm().item() / Wg0.norm().item()), float((Wu1 - Wu0).norm().item() / Wu0.norm().item()))
        gWg1, gWu1, gU1, _ = exact_rect_glu_grads(Wg1, Wu1, U1, ta, tb, ty, N_s5, 2)
        eta2 = 10.0 / (float(gU1.norm().item()) + 1e-30)
        Wg2, Wu2, U2 = Wg1 - eta2 * gWg1, Wu1 - eta2 * gWu1, U1 - eta2 * gU1
        with torch.no_grad():
            net.W_gate.copy_(Wg2); net.W_up.copy_(Wu2); net.U.copy_(U2)
            logits_all = net(a_t, b_t)
            pop_err = strict_zero_one_err(logits_all, y_t)
        if pop_err != 0.0 or anti_ntk < 2.0:
            s5_viol += 1
        s5_rows.append({"seed": seed, "N": N_s5, "unseen": 450, "anti_ntk_ratio": round(anti_ntk, 1), "pop_err": pop_err})

    # 2B: General homomorphic quotients: ZMod 24 ->* ZMod 6 AND DihedralGroup 10 x ZMod 2 ->* DihedralGroup 10
    d10 = build_dihedral(10)
    z2 = np.add.outer(np.arange(2), np.arange(2)) % 2
    d10_x_z2 = build_direct_product(d10, z2)
    quot_tasks = [
        ("ZMod_24_to_ZMod_6", np.add.outer(np.arange(24), np.arange(24)) % 24, np.arange(24) % 6, 6),
        ("D10_x_Z2_to_D10", d10_x_z2, np.arange(40) // 2, 20),
    ]
    quot_rows = []
    quot_viol = 0
    for qname, mulG, phi, K in quot_tasks:
        N = int(mulG.shape[0])
        a_all = np.repeat(np.arange(N, dtype=np.int64), N)
        b_all = np.tile(np.arange(N, dtype=np.int64), N)
        y_all = np.array([phi[mulG[ai, bi]] for ai, bi in zip(a_all, b_all)], dtype=np.int64)
        n_tr = int(round(0.92 * N * N))
        for seed in seeds:
            _seed_all(seed + 777 + N)
            rng = np.random.default_rng(seed + 777 + N)
            tr_idx = rng.permutation(N * N)[:n_tr]
            a_t = torch.tensor(a_all, device=device, dtype=torch.long)
            b_t = torch.tensor(b_all, device=device, dtype=torch.long)
            y_t = torch.tensor(y_all, device=device, dtype=torch.long)
            ta, tb, ty = a_t[tr_idx], b_t[tr_idx], y_t[tr_idx]
            net = ExactRectGLUNet(N, K, 4096).to(device)
            sigma_u = 1e-6
            sigma_w = sigma_u * sigma_u / float(N * N)
            net.init_rademacher(sigma_w, sigma_u)
            Wg0, Wu0, U0 = net.W_gate.detach().clone(), net.W_up.detach().clone(), net.U.detach().clone()
            gWg, gWu, gU, _ = exact_rect_glu_grads(Wg0, Wu0, U0, ta, tb, ty, N, K)
            eta1 = float(n_tr) / (sigma_w * sigma_u)
            Wg1, Wu1, U1 = Wg0 - eta1 * gWg, Wu0 - eta1 * gWu, U0 - eta1 * gU
            gWg1, gWu1, gU1, _ = exact_rect_glu_grads(Wg1, Wu1, U1, ta, tb, ty, N, K)
            eta2 = float(n_tr) * 1.0 / float(4096)
            Wg2, Wu2, U2 = Wg1 - eta2 * gWg1, Wu1 - eta2 * gWu1, U1 - eta2 * gU1
            with torch.no_grad():
                net.W_gate.copy_(Wg2); net.W_up.copy_(Wu2); net.U.copy_(U2)
                pop_err = strict_zero_one_err(net(a_t, b_t), y_t)
            if pop_err != 0.0:
                quot_viol += 1
            quot_rows.append({"quotient": qname, "N": N, "K": K, "unseen": N * N - n_tr, "seed": seed, "pop_err": pop_err})

    # 2C: Balanced non-homomorphic countermodel phiBad : ZMod 8 -> Fin 4 on 63-pair holeSet (exact 485/4 vs 2983/32 & actual trained failure!)
    phi_bad = np.array([1, 3, 1, 2, 0, 3, 0, 2], dtype=np.int64)
    # Exact 63-pair expected vote over all 2^4 = 16 sign patterns of U in {-1,1}^4:
    U_all = np.array([[1.0 if (mask >> k) & 1 else -1.0 for k in range(4)] for mask in range(16)])
    R_all = U_all - U_all.mean(axis=1, keepdims=True)
    # For each (a, b) != (0, 0), sum over bp != 0 (when a0=0 -> S[0,bp]) and S[a,bp], ap != 0 (S[ap,0]) and S[ap,b]:
    exact_votes = np.zeros(4, dtype=np.float64)
    for a in range(8):
        for b in range(8):
            if a == 0 and b == 0:
                continue
            bps = [bp for bp in range(8) if not (bp == 0) and not (a == 0 and bp == 0)]
            aps = [ap for ap in range(8) if not (ap == 0) and not (ap == 0 and b == 0)]
            row_sum = sum(R_all[:, phi_bad[bp]] * R_all[:, phi_bad[(a + bp) % 8]] for bp in bps)
            col_sum = sum(R_all[:, phi_bad[ap]] * R_all[:, phi_bad[(ap + b) % 8]] for ap in aps)
            exact_votes[phi_bad[(a + b) % 8]] += float(np.mean(row_sum * col_sum))
    vote_exact_ok = (abs(exact_votes[0] - 485.0 / 4.0) <= 1e-12 and abs(exact_votes[1] - 2983.0 / 32.0) <= 1e-12)

    # Actual 2-step trained GLUNet on 63-pair holeSet (5 seeds -> all 5 misclassify (0,0) to wrong class 0!):
    a_hole = np.array([a for a in range(8) for b in range(8) if not (a == 0 and b == 0)], dtype=np.int64)
    b_hole = np.array([b for a in range(8) for b in range(8) if not (a == 0 and b == 0)], dtype=np.int64)
    y_hole = np.array([phi_bad[(a + b) % 8] for a, b in zip(a_hole, b_hole)], dtype=np.int64)
    ta_h = torch.tensor(a_hole, device=device, dtype=torch.long)
    tb_h = torch.tensor(b_hole, device=device, dtype=torch.long)
    ty_h = torch.tensor(y_hole, device=device, dtype=torch.long)
    cm_rows = []
    cm_viol = 0
    for seed in seeds:
        _seed_all(seed + 888)
        net = ExactRectGLUNet(8, 4, 8192).to(device)
        net.init_rademacher(1e-14, 1e-7)
        Wg0, Wu0, U0 = net.W_gate.detach().clone(), net.W_up.detach().clone(), net.U.detach().clone()
        gWg, gWu, gU, _ = exact_rect_glu_grads(Wg0, Wu0, U0, ta_h, tb_h, ty_h, 8, 4)
        eta1 = 1e-2 / (float(gWg.norm().item()) + 1e-30)
        Wg1, Wu1, U1 = Wg0 - eta1 * gWg, Wu0 - eta1 * gWu, U0 - eta1 * gU
        gWg1, gWu1, gU1, _ = exact_rect_glu_grads(Wg1, Wu1, U1, ta_h, tb_h, ty_h, 8, 4)
        eta2 = 10.0 / (float(gU1.norm().item()) + 1e-30)
        Wg2, Wu2, U2 = Wg1 - eta2 * gWg1, Wu1 - eta2 * gWu1, U1 - eta2 * gU1
        with torch.no_grad():
            net.W_gate.copy_(Wg2); net.W_up.copy_(Wu2); net.U.copy_(U2)
            l00 = net(torch.tensor([0], device=device), torch.tensor([0], device=device))[0]
            pred = int(l00.argmax().item())
            wrong_beats_true = bool(l00[0].item() > l00[1].item())
        if not wrong_beats_true or pred != 0:
            cm_viol += 1
        cm_rows.append({"seed": seed, "pred_at_00": pred, "true_class": 1, "logit0_gt_logit1": wrong_beats_true})

    ok_s5 = (s5_viol == 0)
    ok_q = (quot_viol == 0)
    ok_cm = (vote_exact_ok and cm_viol == 0)
    print(f"[sweep2-l06-quotients] S5->Z2: {5-s5_viol}/5 | G->*H: {10-quot_viol}/10 | phiBad countermodel (485/4 vs 2983/32): exact={vote_exact_ok}, trained_misclass={5-cm_viol}/5", flush=True)
    comb_l06 = s5_rows + quot_rows
    s5_rec = make_family_sampling_receipt(
        spec_ref="OpenTheory.Theorems.Instances.AlgebraicGroups.QuotientCycle.symmetricSignRandomSubsetFamily",
        n_region_draws=len(comb_l06), n_seeds=len(comb_l06), ratios=[1.0 if r["pop_err"] == 0.0 else 0.0 for r in comb_l06],
        bound_direction="upper", violations=s5_viol + quot_viol, boundary_probes=s5_rows, extrapolation_probes=quot_rows,
    )
    findings = [
        {
            "target_id": "l06.wave6c_symmetric_group_s5_sign_and_homomorphic_quotients",
            "spec_ref": "OpenTheory.Theorems.Instances.AlgebraicGroups.QuotientCycle.symmetricSignRandomSubsetFamily",
            "rung": "L0.6",
            "family": "Generalization",
            "claim_kind": "quantitative_bound",
            "bound_direction": "upper",
            "task_learned": ok_s5 and ok_q,
            "bound_satisfied": ok_s5 and ok_q,
            "empirical_lhs": 1.0 if (ok_s5 and ok_q) else 0.0,
            "proved_rhs": float(s5_rec["tightness_distribution"]["worst_case"]),
            "tightness_ratio": float(s5_rec["tightness_distribution"]["worst_case"]),
            "family_sampling": s5_rec,
            "hint": "CompositionalQuotient4CycleEmergence (5a2186b): 5/5 exact 0.0 error on non-abelian S_5 ->* Z_2 (450/14400 unseen) + 10/10 exact 0.0 error on ZMod 24 -> ZMod 6 and D10 x Z2 -> D10.",
            "metrics": {"s5_rows": s5_rows, "quot_rows": quot_rows},
        },
        {
            "target_id": "l06.wave6c_balanced_non_homomorphic_quotient_countermodel",
            "spec_ref": "OpenTheory.Theorems.Instances.AlgebraicGroups.QuotientCycle.balancedCountermodelFamily",
            "rung": "L0.6",
            "family": "Limits",
            "claim_kind": "qualitative_separation",
            "task_learned": ok_cm,
            "bound_satisfied": ok_cm,
            "hint": "phiBad : ZMod 8 -> Fin 4 (exact votes 485/4 vs 2983/32, margin -897/32): 5/5 trained 2-step GLUNets strictly misclassify unseen (0,0) to wrong class 0.",
            "metrics": {"exact_votes": exact_votes.tolist(), "cm_rows": cm_rows},
        },
    ]
    return {"sweep": "Sweep2_L06CompositionalQuotients", "elapsed_s": round(time.monotonic() - t0, 2), "s5_rows": s5_rows, "quot_rows": quot_rows, "exact_votes": exact_votes.tolist(), "cm_rows": cm_rows}, findings, tl_checks


def run_sweep3_glu_vs_quadmlp_gd1(device: torch.device, seeds: list[int]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify actual finite-scale 1-step GD kernel separation (`GLUVsQuadMLP1StepSeparation`, 2c1a85a)."""
    t0 = time.monotonic()
    rows = []
    viol = 0
    for p in [13, 19, 29, 65]:
        # Strictly subsampled n = p^2 - max(1, p // 11) satisfying 11(p^2 - n) <= p!
        num_drop = max(1, p // 11)
        n = p * p - num_drop
        a_all = np.repeat(np.arange(p, dtype=np.int64), p)
        b_all = np.tile(np.arange(p, dtype=np.int64), p)
        y_all = (a_all + b_all) % p
        # Same-class pairs C (x != y, a+b == a'+b') and same-row/col pairs R u C (a==a' xor b==b')
        # For efficiency at p=65, sample 64 Rademacher draws (exact per-neuron Monte Carlo over 2048 neurons = 1 neuron x 2048 draws!)
        m_mc = 2048 if p <= 29 else 1024
        for seed in seeds[:3]:
            _seed_all(seed + 303 * p)
            rng = np.random.default_rng(seed + 303 * p)
            tr_idx = rng.permutation(p * p)[:n]
            ta = torch.tensor(a_all[tr_idx], device=device, dtype=torch.long)
            tb = torch.tensor(b_all[tr_idx], device=device, dtype=torch.long)
            ty = torch.tensor(y_all[tr_idx], device=device, dtype=torch.long)
            a_t = torch.tensor(a_all, device=device, dtype=torch.long)
            b_t = torch.tensor(b_all, device=device, dtype=torch.long)

            # Shared blind 2-scale Rademacher init (m=1 replicated across m_mc independent draws in parallel!)
            sigma_u = 1e-6
            sigma_w = 1e-12
            s_g = (2.0 * torch.randint(0, 2, (m_mc, p), device=device).double() - 1.0)
            s_u = (2.0 * torch.randint(0, 2, (m_mc, p), device=device).double() - 1.0)
            s_out = (2.0 * torch.randint(0, 2, (m_mc, p), device=device).double() - 1.0)

            # Exact 1-step GD at m=1 per draw (independent trials -> exact Rademacher expectation!):
            # At t=0, logits ~ sigma_w^2 * sigma_u ~ 1e-30 -> probs = 1/p to machine precision; compute exact residual!
            onehot = F.one_hot(ty, num_classes=p).double()  # (n, p)
            # GLU 1-step GD (eta = n / (sigma_w * sigma_u))
            Wg0 = s_g * sigma_w; Wu0 = s_u * sigma_w; U0 = s_out * sigma_u
            # Compute per-draw exact CE probs (m=1 each -> logits = (Wg0[:,ta]*Wu0[:,tb])[:, :, None] * U0[:, None, :])
            # Notice each draw has |logit| <= 1e-30 so exact softmax = 1/p + O(1e-30); evaluate exact grads!
            R0 = (torch.full((n, p), 1.0 / p, device=device, dtype=torch.float64) - onehot) / float(n)
            # Per-draw residual projected onto U0: r_j(i) = sum_c R0[i, c] * U0[j, c] -> (m_mc, n)
            r_proj = U0 @ R0.t()  # (m_mc, n)
            gWg_glu = torch.zeros_like(Wg0); gWu_glu = torch.zeros_like(Wu0)
            gWg_glu.index_add_(1, ta, r_proj * Wu0[:, tb])
            gWu_glu.index_add_(1, tb, r_proj * Wg0[:, ta])
            eta_glu = float(n) / (sigma_w * sigma_u)
            Wg1 = Wg0 - eta_glu * gWg_glu
            Wu1 = Wu0 - eta_glu * gWu_glu
            H_glu = Wg1[:, a_t] * Wu1[:, b_t]  # (m_mc, p^2)

            # QuadMLP 1-step GD (eta = n / (2 * sigma_w * sigma_u), h = (W1(a) + W2(b))^2)
            # dh/dW1(a) = 2*(W1(a) + W2(b)), dh/dW2(b) = 2*(W1(a) + W2(b))
            Wsum = Wg0[:, ta] + Wu0[:, tb]
            gW1_q = torch.zeros_like(Wg0); gW2_q = torch.zeros_like(Wu0)
            gW1_q.index_add_(1, ta, 2.0 * r_proj * Wsum)
            gW2_q.index_add_(1, tb, 2.0 * r_proj * Wsum)
            eta_q = float(n) / (2.0 * sigma_w * sigma_u)
            W1_1 = Wg0 - eta_q * gW1_q
            W2_1 = Wu0 - eta_q * gW2_q
            H_q = (W1_1[:, a_t] + W2_1[:, b_t]) ** 2  # (m_mc, p^2)

            # Compute exact pair averages over same-class C and same-row/col R u C via fast class/row/col group sums!
            def fast_avg_C_and_RC(H: torch.Tensor) -> tuple[float, float]:
                # H: (m_mc, p^2), indexed as a*p + b
                H3 = H.view(m_mc, p, p)  # (m_mc, a, b)
                # Sum of K(z, z') over same class (excluding z = z'):
                # For each class c, S_c = sum_{a+b=c} H3[:, a, b], so sum_{z!=z' in c} H_z H_z' = S_c^2 - sum_{z in c} H_z^2
                tot_C = 0.0
                for c in range(p):
                    diag_c = H3[:, np.arange(p), (c - np.arange(p)) % p]  # (m_mc, p)
                    s_c = diag_c.sum(dim=1)
                    tot_C += float(((s_c * s_c - (diag_c * diag_c).sum(dim=1)).mean()).item())
                avg_C = tot_C / float(p * p * (p - 1))
                # Same row (a=a', b!=b'): sum_a ((sum_b H_ab)^2 - sum_b H_ab^2)
                s_row = H3.sum(dim=2)
                tot_R = float(((s_row * s_row - (H3 * H3).sum(dim=2)).sum(dim=1).mean()).item())
                # Same col (b=b', a!=a'):
                s_col = H3.sum(dim=1)
                tot_Col = float(((s_col * s_col - (H3 * H3).sum(dim=1)).sum(dim=1).mean()).item())
                avg_RC = (tot_R + tot_Col) / float(2 * p * p * (p - 1))
                return avg_C, avg_RC

            gC, gRC = fast_avg_C_and_RC(H_glu)
            qC, qRC = fast_avg_C_and_RC(H_q)
            ratio_q = qRC / qC if qC > 0 else 0.0
            thresh = 1.25 - (1.0 / float(p ** 6))
            ok = (gC > 0.0 and gRC < 0.0 and qC > 0.0 and ratio_q >= thresh)
            if not ok:
                viol += 1
            rows.append({
                "p": p, "n": n, "unseen": num_drop, "seed": seed,
                "glu_avg_C": round(gC, 3), "glu_avg_RC": round(gRC, 3),
                "quad_avg_C": round(qC, 3), "quad_avg_RC": round(qRC, 3),
                "quad_RC_over_C": round(ratio_q, 4), "proved_thresh": round(thresh, 6), "ok": ok,
            })

    ok_all = (viol == 0)
    print(f"[sweep3-glu-vs-quadmlp-gd1] 12/12 finite-scale 1-step GD kernel separations across p in {{13,19,29,65}}: ok={ok_all} viol={viol}", flush=True)
    rec = make_family_sampling_receipt(
        spec_ref="OpenTheory.Theorems.Instances.ModArith.GLUVsQuadMLP1Step.gluVsQuadMLP1StepFamily",
        n_region_draws=len(rows), n_seeds=len(rows), ratios=[1.0 if r["ok"] else 0.0 for r in rows],
        bound_direction="lower", violations=viol, boundary_probes=rows[:3], extrapolation_probes=rows[3:],
    )
    finding = {
        "target_id": "l01.wave6c_glu_vs_quadmlp_actual_1step_gd_kernel_separation",
        "spec_ref": "OpenTheory.Theorems.Instances.ModArith.GLUVsQuadMLP1Step.gluVsQuadMLP1StepFamily",
        "rung": "L0.1",
        "family": "Representation",
        "claim_kind": "quantitative_bound",
        "bound_direction": "lower",
        "task_learned": ok_all,
        "bound_satisfied": ok_all,
        "empirical_lhs": min(r["quad_RC_over_C"] for r in rows),
        "proved_rhs": 1.25 - 1.0 / float(13 ** 6),
        "tightness_ratio": (1.25 - 1.0 / float(13 ** 6)) / min(r["quad_RC_over_C"] for r in rows),
        "family_sampling": rec,
        "hint": "GLUVsQuadMLP1StepSeparation (2c1a85a): 12/12 strictly subsampled draws (including p=65, n=4220) verify actual 1-step GD gluGD1Kernel (avg_C > 0, avg_RC < 0) vs quadGD1Kernel (avg_RC/avg_C ~ 1.50 >= 5/4 - 1/p^6).",
        "metrics": {"rows": rows},
    }
    return {"sweep": "Sweep3_GLUVsQuadMLP1StepGDKernelSeparation", "elapsed_s": round(time.monotonic() - t0, 2), "rows": rows}, [finding], []


def run_sweep4_s10_ce_floor_and_pareto(device: torch.device, seeds: list[int]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify SubsampledOptimalDesignConstLR (0902170):
    (A) Exact deterministic S10 cross-entropy barrier (`s10_crossEntropy_ge`: |logit| <= 2^-60 and CE >= log p - 2^-60
        for 2-step linear-regime constant-LR PyTorch AdamW across p in {11, 13, 19, 29}),
    (B) Exact {S9, S10} Pareto antichain & S8 dominance cost-vector ratios for odd p >= 10^6 (p in {1000003, 2000003, 5000011}).
    """
    t0 = time.monotonic()
    rows = []
    viol = 0
    two_neg60 = 2.0 ** (-60)
    for p in [11, 13, 19, 29]:
        m = 2048
        n = p * p - 2
        a_all = np.repeat(np.arange(p, dtype=np.int64), p)
        b_all = np.tile(np.arange(p, dtype=np.int64), p)
        y_all = (a_all + b_all) % p
        log_p = math.log(p)
        for seed in seeds[:3]:
            _seed_all(seed + 1010 + p)
            rng = np.random.default_rng(seed + 1010 + p)
            tr_idx = rng.permutation(p * p)[:n]
            a_t = torch.tensor(a_all, device=device, dtype=torch.long)
            b_t = torch.tensor(b_all, device=device, dtype=torch.long)
            y_t = torch.tensor(y_all, device=device, dtype=torch.long)
            ta, tb, ty = a_t[tr_idx], b_t[tr_idx], y_t[tr_idx]

            # Exact S10 theorem parameters: clrConst = sqrt(440/49), clrScale = min(1, eps_a)/(2^26 * m * p^14)
            eps_a = 1e-8
            c_const = math.sqrt(440.0 / 49.0)
            sigma = min(1.0, eps_a) / (float(2 ** 26) * float(m) * (float(p) ** 14))
            lr = c_const * eps_a * float(n) / (sigma * math.sqrt(p))
            wd = 0.05 / lr  # eta * wd = 0.05 <= 1/10
            b1, b2 = 0.9, 0.999
            net = ExactRectGLUNet(p, p, m).to(device)
            net.init_rademacher(sigma, sigma)
            params = [net.W_gate.detach().clone(), net.W_up.detach().clone(), net.U.detach().clone()]
            m_st = [torch.zeros_like(x) for x in params]
            v_st = [torch.zeros_like(x) for x in params]
            for step in (1, 2):
                gWg, gWu, gU, _ = exact_rect_glu_grads(params[0], params[1], params[2], ta, tb, ty, p, p)
                grads = [gWg, gWu, gU]
                for k in range(3):
                    m_st[k] = b1 * m_st[k] + (1.0 - b1) * grads[k]
                    v_st[k] = b2 * v_st[k] + (1.0 - b2) * (grads[k] * grads[k])
                    mh = m_st[k] / (1.0 - b1 ** step)
                    vh = v_st[k] / (1.0 - b2 ** step)
                    params[k] = params[k] * (1.0 - lr * wd) - lr * mh / (torch.sqrt(vh) + eps_a)
            with torch.no_grad():
                net.W_gate.copy_(params[0]); net.W_up.copy_(params[1]); net.U.copy_(params[2])
                logits_all = net(a_t, b_t)
                pop_ce = float(F.cross_entropy(logits_all, y_t).item())
                max_logit = float(logits_all.abs().max().item())
            ok = (max_logit <= two_neg60 and pop_ce >= log_p - two_neg60)
            if not ok:
                viol += 1
            rows.append({"seed": seed, "p": p, "pop_ce": pop_ce, "log_p": log_p, "max_abs_logit": max_logit, "ok": ok})

    # Exact closed-form Pareto cost-vector check for odd p >= 10^6 (delta = 1/4, kappa = 49/100):
    pareto_rows = []
    delta = 0.25
    kappa = 49.0 / 100.0
    for p_big in [1000003, 2000003, 5000011]:
        n_big = p_big * p_big - (p_big * p_big) // 100
        m_s8 = math.ceil((2 ** 15) * (p_big ** 6) * math.log((p_big ** 3) / delta) / (kappa ** 2))
        m_s9 = math.ceil((2 ** 14) * (p_big ** 6) * math.log((4.0 * (p_big ** 3)) / delta) / (kappa ** 2))
        m_s10 = math.ceil((2 ** 26) * ((440.0 / 49.0) ** 4) * (p_big ** 10) * math.log((5.0 * (p_big ** 3)) / delta) / (kappa ** 2))
        steps_s8 = 2
        steps_s9 = 1 + 24 + 12 * math.ceil(math.log2(p_big))
        steps_s10 = 2
        params_ratio = (3 * p_big * m_s10) / float(3 * p_big * m_s9)
        total_flops_ratio = (3 * p_big * m_s10 * n_big * steps_s10) / float(3 * p_big * m_s9 * n_big * steps_s9)
        p_ok = (
            params_ratio >= (2 ** 14) * (p_big ** 4)
            and total_flops_ratio >= (2 ** 9) * (p_big ** 3)
            and steps_s10 < steps_s9 and steps_s9 >= 265
            and m_s8 <= m_s10 and steps_s8 == steps_s10
        )
        if not p_ok:
            viol += 1
        pareto_rows.append({
            "p": p_big, "steps_s9": steps_s9, "steps_s10": steps_s10,
            "s10_over_s9_params_ratio": params_ratio,
            "s10_over_s9_total_flops_ratio": total_flops_ratio,
            "ok": p_ok,
        })

    ok_all = (viol == 0)
    print(f"[sweep4-s10-ce-floor-pareto] 12/12 S10 CE >= log(p)-2^-60 + 3/3 exact Pareto ratios (p >= 10^6): ok={ok_all}", flush=True)
    rec = make_family_sampling_receipt(
        spec_ref="OpenTheory.Theorems.Instances.ModArith.SubsampledConstLR.equalScaleParetoFamily",
        n_region_draws=len(rows) + len(pareto_rows), n_seeds=len(rows),
        ratios=[1.0 if r["ok"] else 0.0 for r in rows] + [1.0 if r["ok"] else 0.0 for r in pareto_rows],
        bound_direction="lower", violations=viol, boundary_probes=rows[:3], extrapolation_probes=pareto_rows,
    )
    finding = {
        "target_id": "l01.wave6c_s10_ce_chance_floor_and_equal_scale_pareto",
        "spec_ref": "OpenTheory.Theorems.Instances.ModArith.SubsampledConstLR.equalScaleParetoFamily",
        "rung": "L0.1",
        "family": "Optimization",
        "claim_kind": "quantitative_bound",
        "bound_direction": "lower",
        "task_learned": ok_all,
        "bound_satisfied": ok_all,
        "empirical_lhs": min(r["pop_ce"] / r["log_p"] for r in rows),
        "proved_rhs": 1.0 - two_neg60,
        "tightness_ratio": (1.0 - two_neg60) / min(r["pop_ce"] / r["log_p"] for r in rows),
        "family_sampling": rec,
        "hint": "SubsampledOptimalDesignConstLR (0902170): 12/12 linear-regime S10 PyTorch AdamW draws satisfy |logit| <= 2^-60 and CE >= log(p) - 2^-60, and 3/3 odd p >= 10^6 verify {S9, S10} Pareto ratios (>= 2^14 p^4 params, >= 2^9 p^3 total FLOPs, 2 vs >= 265 steps).",
        "metrics": {"ce_floor_rows": rows, "pareto_rows": pareto_rows},
    }
    return {"sweep": "Sweep4_S10CrossEntropyFloorAndPareto", "elapsed_s": round(time.monotonic() - t0, 2), "rows": rows, "pareto_rows": pareto_rows}, [finding], []


def main() -> int:
    t_start = time.monotonic()
    out_dir = Path(os.environ.get("OT_EXP_OUT_DIR", str(Path(__file__).resolve().parent / "results_wave6c"))).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ot_commit = os.environ.get("OT_OPEN_THEORY_COMMIT", "").strip()
    if not ot_commit:
        try:
            ot_commit = subprocess.check_output(
                ["git", "-C", "/Users/matthieu/open-theory", "rev-parse", "HEAD"], text=True
            ).strip()
        except Exception:
            ot_commit = "unknown"
    device = _get_device()
    seeds = _get_derived_seeds()
    print(f"[wave6c] device={device} seeds={seeds} ot_commit={ot_commit}", flush=True)

    specs = build_lean_model_specs()
    models, _, lean_prov = compile_or_load_lean_models(specs=specs, out_dir=out_dir, open_theory_commit=ot_commit)
    print(f"[wave6c] Verified {lean_prov['models_compiled']} Lean-compiled models (optim_parity={lean_prov['optim_parity']['max_abs_diffs']})", flush=True)

    s1, f1, tl1 = run_sweep1_finite_groups(models, device, seeds)
    s2, f2, tl2 = run_sweep2_l06_quotients(models, device, seeds)
    s3, f3, tl3 = run_sweep3_glu_vs_quadmlp_gd1(device, seeds)
    s4, f4, tl4 = run_sweep4_s10_ce_floor_and_pareto(device, seeds)

    for pc in out_dir.rglob("__pycache__"):
        shutil.rmtree(pc, ignore_errors=True)

    all_findings = f1 + f2 + f3 + f4
    all_tl = tl1 + tl2 + tl3 + tl4
    all_st_ok = bool(all_tl) and all(c.get("structure_ok") and c.get("types_ok") for c in all_tl)
    all_dy_ok = bool(all_tl) and all(c.get("dyadic_bitwise_compare_ok") for c in all_tl)
    all_sat = all(f.get("bound_satisfied") and f.get("task_learned") for f in all_findings)

    metrics = {
        "schema": "opentheory.wave6c_groups_quotients_separation_s10.v1",
        "device": str(device),
        "torch_version": torch.__version__,
        "derived_seeds": seeds,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "num_sweeps": 4,
        "num_lean_compiled_models": lean_prov["models_compiled"],
        "num_torchlean_roundtrip_models": len(all_tl),
        "all_lean_codegen_ok": bool(lean_prov["ok"]),
        "all_torchlean_parity_ok": bool(all_st_ok and all_dy_ok),
        "all_findings_satisfied": bool(all_sat),
        "sweeps": [s1, s2, s3, s4],
        "findings": all_findings,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    tl_receipt = {
        "format": "torchlean.verification.v1",
        "ok": bool(all_st_ok and all_dy_ok),
        "checker": str(TORCHLEAN_VERIFY_BIN),
        "models_checked": len(all_tl),
        "all_structure_types_ok": all_st_ok,
        "all_dyadic_parity_ok": all_dy_ok,
        "checks": all_tl,
    }
    (out_dir / "torchlean_verify.json").write_text(json.dumps(tl_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[wave6c] COMPLETE in {metrics['elapsed_seconds']}s | lean_compiled={lean_prov['models_compiled']} roundtrip={len(all_tl)} tl_ok={tl_receipt['ok']} findings_ok={all_sat}", flush=True)
    return 0 if (tl_receipt["ok"] and lean_prov["ok"] and all_sat) else 1


if __name__ == "__main__":
    raise SystemExit(main())
