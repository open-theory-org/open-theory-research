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


if __name__ == "__main__":
    unittest.main()
