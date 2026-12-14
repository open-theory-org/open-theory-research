#!/usr/bin/env python3
"""Bundle entry point for OpenTheory's 9-suite PyTorch + TorchLean IR Predictive Bridge Validation.

Designed to be run via `scripts/verify_bundle.py package` and independently reproduced via
`scripts/verify_bundle.py replay` (locally or on GitHub Actions with SLSA/Sigstore attestation).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

# Locate `run_predictive_suite.py` whether invoked from repo tree or from a sealed bundle directory
_THIS_DIR = Path(__file__).resolve().parent
_CANDIDATE_DIRS = [
    _THIS_DIR,
    Path(__file__).resolve().parents[2] / "experiments" / "predictive_bridge_validation",
    Path.cwd() / "experiments" / "predictive_bridge_validation",
]
for _d in _CANDIDATE_DIRS:
    if (_d / "run_predictive_suite.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
        break

import run_predictive_suite as rps  # type: ignore[import-not-found]


def _collect_torchlean_checks(obj: Any, acc: list[dict[str, Any]]) -> None:
    if isinstance(obj, dict):
        if "model" in obj and "structure_ok" in obj and "types_ok" in obj:
            acc.append(obj)
            return
        for v in obj.values():
            _collect_torchlean_checks(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _collect_torchlean_checks(item, acc)


def main() -> int:
    out_dir = Path(os.environ.get("OT_EXP_OUT_DIR", str(_THIS_DIR / "results"))).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rps.OUT_DIR = out_dir

    suites = [
        rps.run_suite1_compositional_and_archcut(),
        rps.run_suite2_real_text_ntk_and_cascade(),
        rps.run_suite3_graphs_and_l33(),
        rps.run_suite4_l06_b2_deep_resnet_int8(),
        rps.run_suite5_l12_saxe_and_regime_detector(),
        rps.run_suite6_pr3a_graphs_causal_zipf_markov(),
        rps.run_suite7_pr_b1_deep_linear_lge3(),
        rps.run_suite8_pr_b1_relu_feature_learning(),
        rps.run_suite9_pr_b2_softmax_attention_and_spectral_resnet(),
    ]

    tl_checks: list[dict[str, Any]] = []
    _collect_torchlean_checks(suites, tl_checks)
    all_structure_types = bool(tl_checks) and all(c.get("structure_ok") and c.get("types_ok") for c in tl_checks)
    all_dyadic_exact = bool(tl_checks) and all(
        c.get("dyadic_bitwise_compare_ok") or (c.get("dyadic_max_abs_diff") is not None and c["dyadic_max_abs_diff"] <= 1e-12)
        for c in tl_checks
    )

    metrics = {
        "schema": "opentheory.predictive_suite_metrics.v1",
        "suite_source_sha256": hashlib.sha256(Path(rps.__file__).read_bytes()).hexdigest(),
        "num_suites": len(suites),
        "num_torchlean_models": len(tl_checks),
        "all_torchlean_structure_types_ok": all_structure_types,
        "all_torchlean_dyadic_parity_ok": all_dyadic_exact,
        "suites": suites,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    tl_receipt = {
        "format": "torchlean.verification.v1",
        "ok": all_structure_types and all_dyadic_exact,
        "checker": str(rps.TORCHLEAN_VERIFY_BIN),
        "models_checked": len(tl_checks),
        "all_structure_types_ok": all_structure_types,
        "all_dyadic_parity_ok": all_dyadic_exact,
        "checks": tl_checks,
    }
    (out_dir / "torchlean_verify.json").write_text(json.dumps(tl_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[flagship-bundle] suites={len(suites)} torchlean_models={len(tl_checks)} "
        f"structure_types_ok={all_structure_types} dyadic_parity_ok={all_dyadic_exact}"
    )
    return 0 if tl_receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
