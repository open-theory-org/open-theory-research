"""Unit tests for OpenTheory's standalone Verifiable Experiment Bundle verifier & replayer."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_bundle as vb


_HONEST_SCRIPT = """import json, os, random
from pathlib import Path

out_dir = Path(os.environ["OT_EXP_OUT_DIR"])
seeds = [int(s) for s in os.environ["OT_EXP_DERIVED_SEEDS"].split(",")]
vals = []
for s in seeds:
    rng = random.Random(s)
    vals.append(round(rng.random(), 6))
metrics = {"seeds": seeds, "per_seed_ratio": vals, "mean_ratio": round(sum(vals) / len(vals), 6), "bound_satisfied": True}
(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\\n")
(out_dir / "torchlean_verify.json").write_text(json.dumps({"format": "torchlean.verification.v1", "ok": True, "models_checked": 1}) + "\\n")
"""


class VerifyBundleTest(unittest.TestCase):
    def test_derive_seeds_is_deterministic_and_distinct(self) -> None:
        s1 = vb.derive_seeds("OpenTheory.Theorems.Optimization.ReLUFeatureLearning", count=5)
        s2 = vb.derive_seeds("OpenTheory.Theorems.Optimization.ReLUFeatureLearning", count=5)
        s3 = vb.derive_seeds("OpenTheory.Theorems.Optimization.SoftmaxAttentionDynamics", count=5)
        self.assertEqual(s1, s2)
        self.assertEqual(len(set(s1)), 5)
        self.assertNotEqual(s1, s3)

    def test_package_check_replay_and_six_forgery_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "demo.py"
            script.write_text(_HONEST_SCRIPT, encoding="utf-8")
            bundles = root / "bundles"

            rep = vb.package_bundle(
                exp_id="exp-demo-v1",
                target_id="demo.target",
                spec_ref="OpenTheory.Theorems.Demo.main",
                script_path=script,
                out_root=bundles,
                open_theory_commit="07bfe5f1e152c233ae39d9d41f40a6dcfb532e79",
                num_seeds=5,
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["assurance_level"], "specified")
            self.assertTrue(rep["checks"]["deterministic_seed_commitment"])

            bdir = bundles / "exp-demo-v1"
            # Independent replay must reproduce all 5 derived seeds & metrics cleanly
            replay = vb.replay_bundle(bdir, tol=1e-6)
            self.assertTrue(replay["ok"], f"Replay failed: {replay}")
            self.assertTrue(replay["torchlean_replay_ok"])

            # Forgery 1: tamper metrics.json without updating manifest
            orig_metrics = (bdir / "metrics.json").read_text(encoding="utf-8")
            (bdir / "metrics.json").write_text('{"mean_ratio": 999.0}\n', encoding="utf-8")
            f1 = vb.check_bundle(bdir)
            self.assertFalse(f1["ok"])
            self.assertFalse(f1["checks"]["file_integrity"])
            (bdir / "metrics.json").write_text(orig_metrics, encoding="utf-8")

            # Forgery 2: inject unlisted file
            (bdir / "secret.txt").write_text("hidden", encoding="utf-8")
            f2 = vb.check_bundle(bdir)
            self.assertFalse(f2["ok"])
            self.assertFalse(f2["checks"]["file_integrity"])
            (bdir / "secret.txt").unlink()

            # Forgery 3: smuggle pickle file (even if re-hashed into manifest!)
            (bdir / "evil.pt").write_bytes(b"not_safe_pickle")
            m = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            orig_manifest = (bdir / "manifest.json").read_text(encoding="utf-8")
            m["files_sha256"]["evil.pt"] = vb.sha256_file(bdir / "evil.pt")
            body = {k: v for k, v in m.items() if k != "bundle_sha256"}
            m["bundle_sha256"] = vb.sha256_bytes(json.dumps(body, indent=2, sort_keys=True).encode("utf-8"))
            (bdir / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            f3 = vb.check_bundle(bdir)
            self.assertFalse(f3["ok"])
            self.assertFalse(f3["checks"]["no_pickle"])
            (bdir / "evil.pt").unlink()
            (bdir / "manifest.json").write_text(orig_manifest, encoding="utf-8")

            # Forgery 4: seed cherry-picking (alter derived_seeds even with re-signed bundle_sha256)
            m4 = json.loads(orig_manifest)
            m4["provenance"]["derived_seeds"] = [42, 43, 44, 45, 46]
            m4["provenance"]["seed"] = 42
            b4 = {k: v for k, v in m4.items() if k != "bundle_sha256"}
            m4["bundle_sha256"] = vb.sha256_bytes(json.dumps(b4, indent=2, sort_keys=True).encode("utf-8"))
            (bdir / "manifest.json").write_text(json.dumps(m4, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            f4 = vb.check_bundle(bdir)
            self.assertFalse(f4["ok"])
            self.assertFalse(f4["checks"]["deterministic_seed_commitment"])
            (bdir / "manifest.json").write_text(orig_manifest, encoding="utf-8")

            # Forgery 5: dishonest assurance_level='specified' when torchlean_verify.json has ok=False
            orig_tl = (bdir / "torchlean_verify.json").read_text(encoding="utf-8")
            (bdir / "torchlean_verify.json").write_text('{"ok": false}\n', encoding="utf-8")
            m5 = json.loads(orig_manifest)
            m5["files_sha256"]["torchlean_verify.json"] = vb.sha256_file(bdir / "torchlean_verify.json")
            b5 = {k: v for k, v in m5.items() if k != "bundle_sha256"}
            m5["bundle_sha256"] = vb.sha256_bytes(json.dumps(b5, indent=2, sort_keys=True).encode("utf-8"))
            (bdir / "manifest.json").write_text(json.dumps(m5, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            f5 = vb.check_bundle(bdir)
            self.assertFalse(f5["ok"])
            self.assertFalse(f5["checks"]["assurance_honesty"])
            (bdir / "torchlean_verify.json").write_text(orig_tl, encoding="utf-8")
            (bdir / "manifest.json").write_text(orig_manifest, encoding="utf-8")

            # Forgery 6: re-hashed lied metrics caught by independent replay!
            lied = json.loads(orig_metrics)
            lied["mean_ratio"] = 0.0001
            (bdir / "metrics.json").write_text(json.dumps(lied, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            m6 = json.loads(orig_manifest)
            m6["files_sha256"]["metrics.json"] = vb.sha256_file(bdir / "metrics.json")
            b6 = {k: v for k, v in m6.items() if k != "bundle_sha256"}
            m6["bundle_sha256"] = vb.sha256_bytes(json.dumps(b6, indent=2, sort_keys=True).encode("utf-8"))
            (bdir / "manifest.json").write_text(json.dumps(m6, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            self.assertTrue(vb.check_bundle(bdir)["ok"])  # passes static hash check...
            f6 = vb.replay_bundle(bdir, tol=1e-4)  # ...but independent replay catches the lie!
            self.assertFalse(f6["ok"])
            self.assertGreater(f6["metric_diffs_count"], 0)

            # Helper to re-sign a tampered metrics.json to test semantic anti-self-deception checks
            def _resign_metrics(payload: dict) -> dict:
                (bdir / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                mm = json.loads(orig_manifest)
                mm["files_sha256"]["metrics.json"] = vb.sha256_file(bdir / "metrics.json")
                bb = {k: v for k, v in mm.items() if k != "bundle_sha256"}
                mm["bundle_sha256"] = vb.sha256_bytes(json.dumps(bb, indent=2, sort_keys=True).encode("utf-8"))
                (bdir / "manifest.json").write_text(json.dumps(mm, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                return vb.check_bundle(bdir)

            # Forgery 7: hardcoded tightness_ratio without (proved_rhs, empirical_lhs)
            f7 = _resign_metrics({
                "findings": [{
                    "target_id": "t.hardcoded",
                    "claim_kind": "quantitative_bound",
                    "bound_satisfied": True,
                    "tightness_ratio": 1.15,
                }]
            })
            self.assertFalse(f7["ok"])
            self.assertFalse(f7["checks"]["finding_honesty"])

            # Forgery 8: lied tightness_ratio inconsistent with proved_rhs / empirical_lhs
            f8 = _resign_metrics({
                "findings": [{
                    "target_id": "t.lied_ratio",
                    "claim_kind": "quantitative_bound",
                    "bound_satisfied": True,
                    "empirical_lhs": 1.0,
                    "proved_rhs": 50.0,
                    "tightness_ratio": 1.2,
                }]
            })
            self.assertFalse(f8["ok"])
            self.assertFalse(f8["checks"]["finding_honesty"])

            # Forgery 9: lied bound_satisfied=true when empirical_lhs > proved_rhs
            f9 = _resign_metrics({
                "findings": [{
                    "target_id": "t.lied_bound",
                    "claim_kind": "quantitative_bound",
                    "bound_satisfied": True,
                    "empirical_lhs": 10.0,
                    "proved_rhs": 5.0,
                    "tightness_ratio": 0.5,
                }]
            })
            self.assertFalse(f9["ok"])
            self.assertFalse(f9["checks"]["finding_honesty"])

            # Forgery 10a: qualitative_separation smuggling a numeric tightness_ratio
            f10a = _resign_metrics({
                "findings": [{
                    "target_id": "t.qual_ratio",
                    "claim_kind": "qualitative_separation",
                    "bound_satisfied": True,
                    "task_learned": True,
                    "tightness_ratio": 1.25,
                }]
            })
            self.assertFalse(f10a["ok"])
            self.assertFalse(f10a["checks"]["finding_honesty"])

            # Forgery 10b: unlearned model (task_learned=false) claiming bound_satisfied=true
            f10b = _resign_metrics({
                "findings": [{
                    "target_id": "t.unlearned_chance",
                    "claim_kind": "qualitative_separation",
                    "bound_satisfied": True,
                    "task_learned": False,
                    "tightness_ratio": None,
                }]
            })
            self.assertFalse(f10b["ok"])
            self.assertFalse(f10b["checks"]["finding_honesty"])

            # Clean honest bundle with both quantitative_bound & qualitative_separation passes!
            clean_ok = _resign_metrics({
                "findings": [
                    {
                        "target_id": "t.honest_quant",
                        "claim_kind": "quantitative_bound",
                        "bound_satisfied": True,
                        "task_learned": True,
                        "empirical_lhs": 2.0,
                        "proved_rhs": 2.4,
                        "tightness_ratio": 1.2,
                    },
                    {
                        "target_id": "t.honest_qual",
                        "claim_kind": "qualitative_separation",
                        "bound_satisfied": True,
                        "task_learned": True,
                        "tightness_ratio": None,
                    },
                    {
                        "target_id": "t.honest_unlearned",
                        "claim_kind": "qualitative_separation",
                        "bound_satisfied": False,
                        "task_learned": False,
                        "tightness_ratio": None,
                    },
                ]
            })
            self.assertTrue(clean_ok["ok"], f"Honest findings rejected: {clean_ok}")
            self.assertTrue(clean_ok["checks"]["finding_honesty"])

    def test_four_pillar_family_sampling_and_forgeries(self) -> None:
        import family_sampler as fs

        spec = "OpenTheory.Theorems.Optimization.DemoFamily"
        rng1 = fs.derive_family_rng(spec, "region")
        rng2 = fs.derive_family_rng(spec, "region")
        self.assertEqual([rng1.random() for _ in range(5)], [rng2.random() for _ in range(5)])

        ratios = [1.05 + 0.03 * i for i in range(20)]  # max = 1.62
        receipt = fs.make_family_sampling_receipt(
            spec_ref=spec,
            n_region_draws=20,
            n_seeds=5,
            ratios=ratios,
            violations=0,
            bound_direction="upper",
            boundary_probes=[{"dropped_hypothesis": "wd < 1/Lambda", "observed_break": True}],
            extrapolation_probes=[{"scale_mult": 4, "bound_satisfied": True, "tightness_ratio": 1.62}],
        )
        ok, errs = vb.check_findings_honesty({
            "findings": [{
                "target_id": "t.fuzzed",
                "claim_kind": "quantitative_bound",
                "bound_satisfied": True,
                "task_learned": True,
                "empirical_lhs": 1.0,
                "proved_rhs": 1.62,
                "tightness_ratio": 1.62,
                "family_sampling": receipt,
            }]
        })
        self.assertTrue(ok, f"Valid 4-pillar receipt rejected: {errs}")

        # Forgery A: hiding violations while claiming bound_satisfied=True
        bad_viol = dict(receipt, violations=1)
        ok_v, _ = vb.check_findings_honesty({
            "findings": [{
                "target_id": "t.fuzzed",
                "claim_kind": "quantitative_bound",
                "bound_satisfied": True,
                "task_learned": True,
                "empirical_lhs": 1.0,
                "proved_rhs": 1.62,
                "tightness_ratio": 1.62,
                "family_sampling": bad_viol,
            }]
        })
        self.assertFalse(ok_v)

        # Forgery B: reporting median as tightness_ratio instead of worst_case
        ok_m, _ = vb.check_findings_honesty({
            "findings": [{
                "target_id": "t.fuzzed",
                "claim_kind": "quantitative_bound",
                "bound_satisfied": True,
                "task_learned": True,
                "empirical_lhs": 1.0,
                "proved_rhs": 1.25,
                "tightness_ratio": 1.25,
                "family_sampling": receipt,
            }]
        })
        self.assertFalse(ok_m)

        # Forgery C: fewer than 10 region draws
        bad_n = dict(receipt, n_region_draws=3)
        ok_n, _ = vb.check_findings_honesty({
            "findings": [{
                "target_id": "t.fuzzed",
                "claim_kind": "quantitative_bound",
                "bound_satisfied": True,
                "task_learned": True,
                "empirical_lhs": 1.0,
                "proved_rhs": 1.62,
                "tightness_ratio": 1.62,
                "family_sampling": bad_n,
            }]
        })
        self.assertFalse(ok_n)

    def test_lean_codegen_provenance_and_forgeries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "demo_lc.py"
            script.write_text(
                _HONEST_SCRIPT
                + """
import hashlib
gen_dir = out_dir / "lean_generated"
gen_dir.mkdir(exist_ok=True)
py_file = gen_dir / "glu.py"
py_file.write_text("import torch\\nclass LeanGLU(torch.nn.Module): pass\\n", encoding="utf-8")
py_sha = hashlib.sha256(py_file.read_bytes()).hexdigest()
lc = {
    "format": "opentheory.lean_codegen_provenance.v1",
    "compiler": "tools/export_pytorch.lean -> TorchLean Export.IRPyTorch.emit",
    "open_theory_commit": "07bfe5f1e152c233ae39d9d41f40a6dcfb532e79",
    "ok": True,
    "models_compiled": 1,
    "ref_tol": 1e-12,
    "models": [{
        "key": "glu",
        "lean_arch_name": "OpenTheory.Objects.Architecture.Zoo.gluNet 22 22 11",
        "class_name": "LeanGLU",
        "rel_py_path": "lean_generated/glu.py",
        "py_sha256": py_sha,
        "ir_node_count": 5,
        "ir_well_formed": True,
        "ir_well_shaped": True,
        "lean_arch_ref_max_abs_diff": 1.1e-15,
        "batch_broadcast_max_abs_diff": 0.0,
        "ok": True,
    }],
    "optim_parity": {"ok": True, "tol": 1e-12, "max_abs_diffs": {"sgd": 0.0, "adamw": 0.0}},
}
(out_dir / "lean_compiled_models.json").write_text(json.dumps(lc, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
""",
                encoding="utf-8",
            )
            bundles = root / "bundles"
            rep = vb.package_bundle(
                exp_id="exp-lc-v1",
                target_id="demo.lc",
                spec_ref="OpenTheory.Theorems.Demo.lc",
                script_path=script,
                out_root=bundles,
                open_theory_commit="07bfe5f1e152c233ae39d9d41f40a6dcfb532e79",
                num_seeds=3,
            )
            self.assertTrue(rep["ok"], f"Valid lean_codegen bundle failed: {rep}")
            self.assertTrue(rep["checks"]["lean_codegen_provenance"])

            bdir = bundles / "exp-lc-v1"
            orig_manifest = (bdir / "manifest.json").read_text(encoding="utf-8")
            orig_lc = json.loads((bdir / "lean_compiled_models.json").read_text(encoding="utf-8"))

            def _resign_lc(payload: dict) -> dict:
                (bdir / "lean_compiled_models.json").write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                mm = json.loads(orig_manifest)
                mm["files_sha256"]["lean_compiled_models.json"] = vb.sha256_file(bdir / "lean_compiled_models.json")
                bb = {k: v for k, v in mm.items() if k != "bundle_sha256"}
                mm["bundle_sha256"] = vb.sha256_bytes(json.dumps(bb, indent=2, sort_keys=True).encode("utf-8"))
                (bdir / "manifest.json").write_text(json.dumps(mm, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                return vb.check_bundle(bdir)

            # Forgery 1: huge Lean Arch.apply vs PyTorch ref discrepancy
            bad1 = json.loads(json.dumps(orig_lc))
            bad1["models"][0]["lean_arch_ref_max_abs_diff"] = 1e-3
            r1 = _resign_lc(bad1)
            self.assertFalse(r1["ok"])
            self.assertFalse(r1["checks"]["lean_codegen_provenance"])

            # Forgery 2: mismatched open_theory_commit
            bad2 = json.loads(json.dumps(orig_lc))
            bad2["open_theory_commit"] = "deadbeef"
            r2 = _resign_lc(bad2)
            self.assertFalse(r2["ok"])
            self.assertFalse(r2["checks"]["lean_codegen_provenance"])

            # Forgery 3: broken optimizer step parity
            bad3 = json.loads(json.dumps(orig_lc))
            bad3["optim_parity"]["max_abs_diffs"]["adamw"] = 0.05
            r3 = _resign_lc(bad3)
            self.assertFalse(r3["ok"])
            self.assertFalse(r3["checks"]["lean_codegen_provenance"])


if __name__ == "__main__":
    unittest.main()
