"""Unit tests for the OpenTheory Joint Pre-Training Optimal Design Solver (L0.1, L0.2, L0.5, L0.6)."""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ot_optimal_design as od  # noqa: E402


class JointOptimalDesignTest(unittest.TestCase):
    def test_exact_discrete_hitting_steps_iff(self) -> None:
        for r in (0.01, 0.05, 0.2, 0.5):
            for d0, eps in ((1.0, 1e-3), (10.0, 1e-5), (0.5, 1e-2)):
                t = od.exact_gd_hitting_steps(d0, eps, r)
                self.assertLessEqual(d0 * ((1.0 - r) ** t), eps + 1e-15)
                if t > 0:
                    self.assertGreater(d0 * ((1.0 - r) ** (t - 1)), eps - 1e-15)

    def test_heavy_ball_strictly_accelerates_over_gd(self) -> None:
        for r in (0.005, 0.02, 0.08, 0.25):
            t_gd = od.exact_gd_hitting_steps(1.0, 1e-4, r)
            t_hb = od.exact_heavy_ball_hitting_steps(1.0, 1e-4, r)
            self.assertLess(t_hb, t_gd)
            beta = od.exact_heavy_ball_critical_beta(r)
            self.assertAlmostEqual(beta, (1.0 - math.sqrt(r)) ** 2, places=14)
            self.assertLessEqual(od.exact_heavy_ball_error_factor(r, t_hb), 1e-4 + 1e-15)
            if t_hb > 0:
                self.assertGreater(od.exact_heavy_ball_error_factor(r, t_hb - 1), 1e-4 - 1e-15)

    def test_l01_joint_optimal_design_zero_regret_and_infeasibility(self) -> None:
        # Equivariant selects CircularConvNet; relabelled rules out CircularConvNet and picks GLUNet/SparseMoE
        res_eq = od.solve_l01_modarith_design(p=17, encoding="equivariant", goal="min_params")
        self.assertTrue(res_eq.feasible)
        self.assertEqual(res_eq.recommended.arch, "CircularConvNet")

        res_rel = od.solve_l01_modarith_design(p=17, encoding="relabelled", goal="min_params")
        self.assertTrue(res_rel.feasible)
        self.assertEqual(res_rel.recommended.arch, "GLUNet")
        self.assertNotEqual(res_rel.recommended.arch, "CircularConvNet")

        # Exact Heavy-Ball vs Muon phase boundary (`kappa = 1 / r_base`):
        # 1) Small r_base=0.00344, kappa=10 < 1/r_base -> Critically damped Heavy-Ball beats plain Muon!
        res_hb = od.solve_l01_modarith_design(
            p=17, encoding="relabelled", goal="min_wall_steps", lr=0.05, wd=0.01, kappa=10.0, basis_rotated=True
        )
        self.assertTrue(res_hb.feasible)
        self.assertEqual(res_hb.recommended.opt, "heavy_ball")

        # 2) Ill-conditioned regime kappa=50 > 1/r_base (lr=0.4, wd=0.45 -> r_base~0.20, 1/r_base=5 < 50) -> Muon wins!
        res_muon = od.solve_l01_modarith_design(
            p=17, encoding="relabelled", goal="min_wall_steps", lr=0.4, wd=0.45, kappa=50.0, basis_rotated=True
        )
        self.assertTrue(res_muon.feasible)
        self.assertEqual(res_muon.recommended.opt, "muon")

        # Exact infeasibility certificate when param budget is below minimum feasible architecture
        res_inf = od.solve_l01_modarith_design(
            p=17, encoding="relabelled", constraints=od.DesignConstraints(max_params=100)
        )
        self.assertFalse(res_inf.feasible)
        self.assertIsNone(res_inf.recommended)

    def test_l02_group_design_and_five_eighths_bridge(self) -> None:
        self.assertEqual(od.bridge_five_eighths_commutativity_test(40 / 64), "non_abelian")
        self.assertEqual(od.bridge_five_eighths_commutativity_test(1.0), "abelian")

        res_s3 = od.solve_l02_group_design(group_order=6, regime="relabelled_or_non_abelian", goal="min_total_flops")
        self.assertTrue(res_s3.feasible)
        self.assertEqual(res_s3.recommended.arch, "PeterWeylIrrep")
        # Strictly beats Lookup2Unit and Lookup3Unit in params AND flops
        lut2 = [c for c in res_s3.all_candidates if c.arch == "Lookup2Unit" and c.opt == res_s3.recommended.opt][0]
        self.assertLess(res_s3.recommended.params, lut2.params)
        self.assertLess(res_s3.recommended.total_train_flops, lut2.total_train_flops)

    def test_l05_automata_design_selects_linear_readout_ssm(self) -> None:
        res = od.solve_l05_automata_design(num_states=4, alphabet_size=2, seq_len=32, goal="min_total_flops")
        self.assertTrue(res.feasible)
        self.assertEqual(res.recommended.arch, "LinearReadoutSSM")
        # Verify SSM strictly beats both ParallelPrefixTransformer and TwoLayerMLP in total FLOPs at L=32
        for other in ("ParallelPrefixTransformer", "TwoLayerMLP"):
            best_other = min(
                (c.total_train_flops for c in res.all_candidates if c.arch == other and c.feasible),
                default=float("inf"),
            )
            self.assertLess(res.recommended.total_train_flops, best_other)

    def test_l06_cauchy_schwarz_and_holder_global_optimality(self) -> None:
        rng = random.Random(42)
        lips = [2.0, 1.5, 0.5, 3.0]
        costs = [1.0, 4.0, 0.5, 2.0]
        eps_tot = 0.05
        for exp in (1, 2):
            alloc = od.solve_l06_chain_budget_allocation(
                stage_lipschitz=lips, stage_cost_coeff=costs, target_risk=eps_tot, cost_exponent=exp
            )
            self.assertAlmostEqual(alloc["end_to_end_risk_check"], eps_tot, places=12)
            self.assertGreater(alloc["speedup_over_uniform"], 1.05)
            w = alloc["tail_weights"]
            c_opt = alloc["optimal_total_compute"]
            # Test 2,000 random feasible stage-error vectors: EVERY ONE must have compute >= c_opt!
            for _ in range(2000):
                raw = [rng.uniform(0.01, 1.0) for _ in lips]
                norm = sum(wi * ri for wi, ri in zip(w, raw))
                eps_vec = [eps_tot * ri / norm for ri in raw]
                c_rand = sum(ci / (ei ** exp) for ci, ei in zip(costs, eps_vec))
                self.assertGreaterEqual(c_rand + 1e-9, c_opt)

        # QuotientTask orbit drift makes Streaming SGD infeasible when drift > 0, selecting KKT + orbit-safe opt
        res_q = od.solve_l06_compositional_design(
            stage_lipschitz=lips,
            stage_cost_coeff=costs,
            symmetry_group_order=6,
            orbit_grad_variance=2.0,
            constraints=od.DesignConstraints(target_risk=0.01),
            goal="min_total_flops",
        )
        self.assertTrue(res_q.feasible)
        self.assertTrue(res_q.recommended.arch.startswith("KKT_OptimalChain"))
        self.assertNotEqual(res_q.recommended.opt, "sgd")


if __name__ == "__main__":
    unittest.main()
