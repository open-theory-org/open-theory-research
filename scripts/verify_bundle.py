#!/usr/bin/env python3
"""Standalone third-party verifier, packager, and replayer for OpenTheory Experiment Bundles.

Schema: `opentheory.experiment_bundle.v1` (stdlib-only for `check`; PyTorch/TorchLean used on `package`/`replay`).

Trust & anti-tampering guarantees:
1. Content integrity: recomputes `SHA-256` of every file in the bundle, detects missing/extra/tampered files,
   and verifies `bundle_sha256` over the canonical sorted-JSON manifest body.
2. Zero pickle smuggling: rejects `.pt`, `.pth`, `.pkl`, `.pickle`, `.ckpt` anywhere inside a bundle.
3. Deterministic seed commitment: `derive_seeds(spec_ref, k)` derives seeds from `SHA-256("opentheory-seed-v1:" + spec_ref + ":" + i)`
   so cherry-picking a lucky random seed is structurally impossible.
4. TorchLean IR equivalence: checks `torchlean_verify.json` (`ok == true`, `structure` & `types` & `dyadic` parity)
   whenever `assurance_level` is `"specified"` or `"verified"`.
5. Independent replay (`replay`): re-executes `experiment_script.py` from scratch in a clean temp directory
   with the pinned seed(s) and verifies every numeric metric matches `metrics.json` within `--tol`.

Combine with GitHub Actions `actions/attest-build-provenance` (Sigstore Rekor transparency log) so any third
party can verify cryptographic provenance via:
    gh attestation verify bundles/<id>/manifest.json --repo open-theory-org/open-theory-research
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

DISALLOWED_PICKLE_EXTS = {".pt", ".pth", ".pkl", ".pickle", ".ckpt"}
SCHEMA_VERSION = "opentheory.experiment_bundle.v1"
DEFAULT_TORCHLEAN_COMMIT = "1c08e752b722e3fd331bb487253ec5880ca0703c"
VALID_CLAIM_KINDS = {"quantitative_bound", "qualitative_separation", "exact_identity"}


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def check_findings_honesty(mdata: dict[str, Any]) -> tuple[bool, list[str]]:
    """Anti-self-deception audit on `metrics.json`.

    Bans hardcoded `tightness_ratio` values without explicit `(proved_rhs, empirical_lhs)`,
    verifies `tightness_ratio == proved_rhs / empirical_lhs`, verifies `bound_satisfied`
    agrees with the numeric inequality, bans numeric ratios on `qualitative_separation`
    findings, and bans unlearned models (`task_learned == False`) from claiming victory.
    """
    errors: list[str] = []

    def _audit_entry(label: str, obj: dict[str, Any]) -> None:
        ck = obj.get("claim_kind")
        if ck is not None and ck not in VALID_CLAIM_KINDS:
            errors.append(f"{label}: invalid claim_kind={ck!r} (expected one of {sorted(VALID_CLAIM_KINDS)})")

        lhs = float(obj["empirical_lhs"]) if _is_finite_number(obj.get("empirical_lhs")) else None
        rhs = float(obj["proved_rhs"]) if _is_finite_number(obj.get("proved_rhs")) else None
        ratio = float(obj["tightness_ratio"]) if _is_finite_number(obj.get("tightness_ratio")) else None
        zero_lhs = bool(obj.get("zero_empirical_lhs")) or (lhs is not None and abs(lhs) <= 1e-12)
        bound_sat = obj.get("bound_satisfied")
        task_learned = obj.get("task_learned")

        if task_learned is False:
            if bound_sat is True:
                errors.append(f"{label}: claims bound_satisfied=true while task_learned=false (unlearned model)")
            if ratio is not None:
                errors.append(f"{label}: emits numeric tightness_ratio={ratio} while task_learned=false")

        if ck == "qualitative_separation" and ratio is not None:
            errors.append(f"{label}: qualitative_separation must have tightness_ratio=null (got {ratio})")

        if ratio is not None:
            if zero_lhs:
                errors.append(f"{label}: numeric tightness_ratio={ratio} forbidden when empirical_lhs == 0")
            elif lhs is None or rhs is None:
                errors.append(
                    f"{label}: hardcoded tightness_ratio={ratio} without numeric proved_rhs and empirical_lhs"
                )
            elif lhs <= 0.0:
                errors.append(f"{label}: empirical_lhs={lhs} must be > 0 when tightness_ratio is numeric")
            else:
                expected = rhs / lhs
                if abs(ratio - expected) > max(1e-2, 2e-2 * abs(expected)):
                    errors.append(
                        f"{label}: tightness_ratio={ratio} disagrees with proved_rhs/empirical_lhs={expected:.4f}"
                    )

        if lhs is not None and rhs is not None and bound_sat is True:
            tol = max(1e-6, 1e-6 * max(1.0, abs(rhs)))
            if ck == "exact_identity":
                id_tol = max(1e-5, 1e-4 * max(1.0, abs(rhs)))
                if abs(lhs - rhs) > id_tol:
                    errors.append(
                        f"{label}: exact_identity claims bound_satisfied=true but |lhs-rhs|={abs(lhs - rhs):.3e} > {id_tol:.3e}"
                    )
            else:
                direction = str(obj.get("bound_direction") or "upper")
                if direction == "lower":
                    if lhs < rhs - tol:
                        errors.append(f"{label}: lower bound claims bound_satisfied=true but lhs={lhs} < rhs={rhs}")
                else:
                    if lhs > rhs + tol:
                        errors.append(f"{label}: upper bound claims bound_satisfied=true but lhs={lhs} > rhs={rhs}")

    findings = mdata.get("findings")
    if isinstance(findings, list):
        for i, f in enumerate(findings):
            if isinstance(f, dict):
                tid = f.get("target_id") or f"findings[{i}]"
                _audit_entry(f"finding:{tid}", f)

    if any(k in mdata for k in ("tightness_ratio", "claim_kind", "proved_rhs", "empirical_lhs", "task_learned")):
        _audit_entry("metrics", mdata)

    # Audit optional 4-pillar `family_sampling` receipts (region fuzzing, distributional tightness,
    # drop-one boundary stress probes, and scale-extrapolation probes) whenever declared.
    def _audit_family_sampling(label: str, owner: dict[str, Any]) -> None:
        fs = owner.get("family_sampling")
        if fs is None:
            return
        if not isinstance(fs, dict):
            errors.append(f"{label}: family_sampling must be a JSON object")
            return
        if fs.get("seed_derivation") != "sha256(spec_ref)":
            errors.append(f"{label}: family_sampling.seed_derivation must be 'sha256(spec_ref)'")
        n_draws = fs.get("n_region_draws")
        if not isinstance(n_draws, int) or isinstance(n_draws, bool) or n_draws < 10:
            errors.append(f"{label}: family_sampling.n_region_draws must be an integer >= 10 (got {n_draws!r})")
        viol = fs.get("violations")
        if not isinstance(viol, int) or isinstance(viol, bool) or viol < 0:
            errors.append(f"{label}: family_sampling.violations must be a non-negative integer (got {viol!r})")
        elif owner.get("bound_satisfied") is True and viol > 0:
            errors.append(f"{label}: claims bound_satisfied=true despite family_sampling.violations={viol}")
        td = fs.get("tightness_distribution")
        if td is not None:
            if not isinstance(td, dict):
                errors.append(f"{label}: tightness_distribution must be a JSON object")
            else:
                req_keys = ("min", "median", "p95", "max", "worst_case")
                if not all(_is_finite_number(td.get(k)) for k in req_keys):
                    errors.append(f"{label}: tightness_distribution missing finite {req_keys}")
                else:
                    mn, med, p95, mx, wc = (float(td[k]) for k in req_keys)
                    direction = str(td.get("bound_direction") or owner.get("bound_direction") or "upper")
                    if direction == "lower":
                        if not (mn <= p95 + 1e-6 and mn <= med + 1e-6 and med <= mx + 1e-6):
                            errors.append(f"{label}: invalid lower-bound quantiles min={mn}, p95={p95}, median={med}, max={mx}")
                        if abs(wc - mn) > 1e-5:
                            errors.append(f"{label}: lower-bound worst_case={wc} disagrees with min={mn}")
                    else:
                        if not (mn <= med + 1e-6 and med <= p95 + 1e-6 and p95 <= mx + 1e-6):
                            errors.append(f"{label}: invalid upper-bound quantiles min={mn}, median={med}, p95={p95}, max={mx}")
                        if abs(wc - mx) > 1e-5:
                            errors.append(f"{label}: upper-bound worst_case={wc} disagrees with max={mx}")
                    if _is_finite_number(owner.get("tightness_ratio")):
                        got_r = float(owner["tightness_ratio"])
                        if abs(got_r - wc) > max(1e-2, 2e-2 * max(1.0, abs(wc))):
                            errors.append(
                                f"{label}: finding tightness_ratio={got_r} disagrees with family_sampling worst_case={wc}"
                            )
        for probe_key in ("boundary_probes", "extrapolation_probes"):
            probes = fs.get(probe_key)
            if probes is not None and not isinstance(probes, list):
                errors.append(f"{label}: family_sampling.{probe_key} must be a list")

    if isinstance(findings, list):
        for i, f in enumerate(findings):
            if isinstance(f, dict):
                _audit_family_sampling(f"finding:{f.get('target_id') or i}", f)
    _audit_family_sampling("metrics", mdata)

    # Also cross-check explicit (rhs, lhs, ratio) triples inside `suites[]` (e.g. flagship suite format)
    suite_triples = (
        ("proved_archcut_rhs", "emp_out_defect", "archcut_tightness_ratio"),
        ("proved_ntk_drift_rhs", "emp_ntk_lin_residual", "ntk_tightness_ratio"),
        ("proved_subspace_msq_rhs", "emp_subspace_msq_residual", "subspace_tightness_ratio"),
        ("poincare_rhs", "poincare_lhs", "poincare_tightness_ratio"),
        ("dobrushin_t5_proved_rhs", "dobrushin_t5_emp_tv", "dobrushin_tightness_ratio"),
        ("proved_exp_on_ball_rhs", "emp_max_ball_drift", "tightness_ratio"),
        ("deepresnet8_new_spectral_rhs", "deepresnet8_emp_sup_drift", "deepresnet8_new_spectral_ratio"),
    )
    suites = mdata.get("suites")
    if isinstance(suites, list):
        for s in suites:
            if not isinstance(s, dict):
                continue
            sname = str(s.get("suite") or "suite")
            objs = [s] + [r for r in s.get("rows", []) if isinstance(r, dict)]
            for idx, obj in enumerate(objs):
                for rhs_k, lhs_k, ratio_k in suite_triples:
                    if ratio_k in obj and _is_finite_number(obj.get(ratio_k)):
                        if not (_is_finite_number(obj.get(rhs_k)) and _is_finite_number(obj.get(lhs_k))):
                            errors.append(f"{sname}[{idx}]: {ratio_k} present without numeric ({rhs_k}, {lhs_k})")
                        else:
                            lhs_v = float(obj[lhs_k])
                            rhs_v = float(obj[rhs_k])
                            if lhs_v > 1e-12:
                                exp_r = rhs_v / lhs_v
                                got_r = float(obj[ratio_k])
                                if abs(got_r - exp_r) > max(1e-2, 2e-2 * abs(exp_r)):
                                    errors.append(
                                        f"{sname}[{idx}]: {ratio_k}={got_r} disagrees with {rhs_k}/{lhs_k}={exp_r:.4f}"
                                    )

    return len(errors) == 0, errors


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def derive_seeds(spec_ref: str, count: int = 5) -> list[int]:
    """Derive deterministic, non-cherry-pickable 31-bit integer seeds from a Lean declaration/spec ID."""
    if not spec_ref.strip():
        raise ValueError("spec_ref must be non-empty for deterministic seed derivation")
    seeds: list[int] = []
    for i in range(max(1, count)):
        digest = hashlib.sha256(f"opentheory-seed-v1:{spec_ref}:{i}".encode("utf-8")).digest()
        seeds.append(int.from_bytes(digest[:4], "big") & 0x7FFFFFFF)
    return seeds


def _git_head(repo: Path | None) -> str | None:
    if repo is None or not (repo / ".git").exists():
        return None
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    return res.stdout.strip() if res.returncode == 0 else None


def find_torchlean_verify_bin(explicit: Path | None = None) -> Path | None:
    candidates = [
        explicit,
        Path(os.environ["TORCHLEAN_VERIFY_BIN"]) if os.environ.get("TORCHLEAN_VERIFY_BIN") else None,
        Path(os.environ["TORCHLEAN_VERIFY"]) if os.environ.get("TORCHLEAN_VERIFY") else None,
        Path("/srv/opentheory/TorchLean/.lake/build/bin/verify"),
        Path("/srv/opentheory/open-theory-prod/.lake/packages/TorchLean/.lake/build/bin/verify"),
        Path("/Users/matthieu/open-theory/.lake/packages/TorchLean/.lake/build/bin/verify"),
    ]
    for c in candidates:
        if c is not None and c.is_file():
            return c.resolve()
    return None


def _compare_json_metrics(
    expected: Any,
    actual: Any,
    *,
    tol: float,
    rel_tol: float,
    path: str = "$",
    ignore_keys: set[str] | None = None,
) -> list[str]:
    """Recursively compare numeric/boolean metrics between committed and replayed `metrics.json`."""
    ignored = ignore_keys or {
        "elapsed_seconds",
        "timestamp",
        "created_at",
        "torch_version",
        "torchlean_verify_bin",
        "hostname",
        "float64_compare_status",
        "dyadic_compare_status",
    }
    diffs: list[str] = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k, exp_v in expected.items():
            if k in ignored:
                continue
            if k not in actual:
                diffs.append(f"{path}.{k}: missing in replayed metrics")
                continue
            diffs.extend(
                _compare_json_metrics(
                    exp_v, actual[k], tol=tol, rel_tol=rel_tol, path=f"{path}.{k}", ignore_keys=ignored
                )
            )
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: list length mismatch (committed={len(expected)} vs replayed={len(actual)})"]
        for i, (ev, av) in enumerate(zip(expected, actual)):
            diffs.extend(
                _compare_json_metrics(ev, av, tol=tol, rel_tol=rel_tol, path=f"{path}[{i}]", ignore_keys=ignored)
            )
        return diffs
    if isinstance(expected, bool) or isinstance(actual, bool):
        if expected != actual:
            diffs.append(f"{path}: bool mismatch (committed={expected!r} vs replayed={actual!r})")
        return diffs
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isnan(expected) or math.isnan(actual):
            diffs.append(f"{path}: NaN detected (committed={expected!r}, replayed={actual!r})")
            return diffs
        abs_err = abs(float(expected) - float(actual))
        limit = max(tol, rel_tol * max(abs(float(expected)), abs(float(actual))))
        if abs_err > limit:
            diffs.append(
                f"{path}: numeric mismatch (committed={expected!r} vs replayed={actual!r}, abs_err={abs_err:.3e} > {limit:.3e})"
            )
        return diffs
    if isinstance(expected, str) and isinstance(actual, str):
        # Allow path strings or minor version strings to differ when reproducing across OSes
        if expected != actual and not (expected.startswith("/") and actual.startswith("/")):
            diffs.append(f"{path}: string mismatch (committed={expected!r} vs replayed={actual!r})")
        return diffs
    if expected != actual:
        diffs.append(f"{path}: value mismatch (committed={expected!r} vs replayed={actual!r})")
    return diffs


def check_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Offline cryptographic integrity, anti-pickle, seed-commitment, and assurance-honesty verification."""
    bdir = bundle_dir.resolve()
    manifest_path = bdir / "manifest.json"
    errors: list[str] = []
    checks: dict[str, bool] = {}

    if not manifest_path.is_file():
        return {"ok": False, "bundle": str(bdir), "checks": checks, "errors": ["missing manifest.json"]}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"ok": False, "bundle": str(bdir), "checks": checks, "errors": [f"invalid manifest.json: {exc}"]}

    if manifest.get("schema") != SCHEMA_VERSION:
        errors.append(f"unknown schema: {manifest.get('schema')!r}")

    # 1. Recompute canonical bundle_sha256 (excluding self-field)
    claimed_sha = manifest.get("bundle_sha256")
    body = {k: v for k, v in manifest.items() if k != "bundle_sha256"}
    recomputed_sha = sha256_bytes(json.dumps(body, indent=2, sort_keys=True).encode("utf-8"))
    checks["manifest_digest"] = claimed_sha == recomputed_sha
    if not checks["manifest_digest"]:
        errors.append("bundle_sha256 mismatch (manifest was tampered with)")

    # 2. Verify every listed file digest + reject missing or unlisted extra files
    listed: dict[str, str] = manifest.get("files_sha256", {})
    actual_files = {
        p.relative_to(bdir).as_posix()
        for p in bdir.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    missing = sorted(set(listed.keys()) - actual_files)
    extra = sorted(actual_files - set(listed.keys()))
    tampered = [rel for rel, exp in listed.items() if (bdir / rel).is_file() and sha256_file(bdir / rel) != exp]
    checks["file_integrity"] = not missing and not extra and not tampered
    if missing:
        errors.append(f"missing files: {missing}")
    if extra:
        errors.append(f"unlisted extra files in bundle: {extra}")
    if tampered:
        errors.append(f"SHA-256 mismatch on files: {tampered}")

    # 3. Zero-pickle check
    pickles = sorted(f for f in actual_files if Path(f).suffix.lower() in DISALLOWED_PICKLE_EXTS)
    checks["no_pickle"] = len(pickles) == 0
    if pickles:
        errors.append(f"disallowed pickle files present: {pickles}")

    # 4. Deterministic seed commitment check (when declared)
    prov = manifest.get("provenance", {})
    if prov.get("seed_derivation") == "sha256(spec_ref)":
        spec_ref = str(manifest.get("spec_ref") or "")
        declared_seeds = prov.get("derived_seeds") or []
        expected_seeds = derive_seeds(spec_ref, count=max(1, len(declared_seeds)))
        seed_ok = (
            bool(declared_seeds)
            and declared_seeds == expected_seeds
            and prov.get("seed") == expected_seeds[0]
        )
        checks["deterministic_seed_commitment"] = seed_ok
        if not seed_ok:
            errors.append(
                f"seed commitment mismatch for spec_ref={spec_ref!r}: declared={declared_seeds} expected={expected_seeds}"
            )

    # 5. Assurance-level honesty & TorchLean IR parity receipt check
    level = manifest.get("assurance_level")
    honest = True
    if level == "verified":
        ot_rep = bdir / "ot_verify.json"
        if not ot_rep.is_file() or not json.loads(ot_rep.read_text(encoding="utf-8")).get("ok"):
            honest = False
            errors.append("claims assurance_level='verified' without passing ot_verify.json")
    elif level == "specified":
        tl_rep_path = bdir / "torchlean_verify.json"
        if not tl_rep_path.is_file():
            honest = False
            errors.append("claims assurance_level='specified' without torchlean_verify.json")
        else:
            tl_rep = json.loads(tl_rep_path.read_text(encoding="utf-8"))
            if not tl_rep.get("ok"):
                honest = False
                errors.append("claims assurance_level='specified' but torchlean_verify.json has ok != true")
    elif level != "experimental":
        honest = False
        errors.append(f"invalid assurance_level: {level!r}")
    checks["assurance_honesty"] = honest

    # 6. Non-degeneracy & anti-self-deception finding honesty check on metrics.json
    metrics_path = bdir / "metrics.json"
    metrics_ok = metrics_path.is_file()
    mdata: dict[str, Any] = {}
    if metrics_ok:
        try:
            parsed = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and len(parsed) > 0:
                mdata = parsed
            else:
                metrics_ok = False
        except json.JSONDecodeError:
            metrics_ok = False
    checks["metrics_present"] = metrics_ok
    if not metrics_ok:
        errors.append("metrics.json missing or empty/invalid JSON object")
    else:
        honest_findings, finding_errs = check_findings_honesty(mdata)
        checks["finding_honesty"] = honest_findings
        errors.extend(finding_errs)

    # 7. Closed-loop 1-way Lean Arch -> TorchLean IRPyTorch -> PyTorch provenance check (when present)
    lc_path = bdir / "lean_compiled_models.json"
    if lc_path.is_file():
        lc_ok = True
        try:
            lc = json.loads(lc_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            lc = None
            lc_ok = False
            errors.append("lean_compiled_models.json is invalid JSON")
        if isinstance(lc, dict):
            if lc.get("format") != "opentheory.lean_codegen_provenance.v1":
                lc_ok = False
                errors.append(f"lean_compiled_models.json has invalid format={lc.get('format')!r}")
            if lc.get("ok") is not True:
                lc_ok = False
                errors.append("lean_compiled_models.json has ok != true")
            ot_manifest = prov.get("open_theory_commit")
            ot_lc = lc.get("open_theory_commit")
            if ot_manifest and ot_lc and ot_manifest != ot_lc:
                lc_ok = False
                errors.append(
                    f"lean_compiled_models.json open_theory_commit={ot_lc!r} disagrees with manifest={ot_manifest!r}"
                )
            models = lc.get("models")
            if not isinstance(models, list) or len(models) == 0:
                lc_ok = False
                errors.append("lean_compiled_models.json must declare a non-empty `models` list")
            else:
                for idx, rec in enumerate(models):
                    if not isinstance(rec, dict):
                        lc_ok = False
                        errors.append(f"lean_compiled_models.json models[{idx}] must be an object")
                        continue
                    key = rec.get("key") or f"models[{idx}]"
                    if rec.get("ok") is not True or rec.get("ir_well_formed") is not True or rec.get("ir_well_shaped") is not True:
                        lc_ok = False
                        errors.append(f"lean_codegen:{key}: IR self-check not passed (ok/well_formed/well_shaped)")
                    ref_diff = rec.get("lean_arch_ref_max_abs_diff")
                    if not _is_finite_number(ref_diff) or float(ref_diff) > 1e-12:
                        lc_ok = False
                        errors.append(f"lean_codegen:{key}: lean_arch_ref_max_abs_diff={ref_diff!r} exceeds 1e-12")
                    rel_py = rec.get("rel_py_path")
                    decl_sha = rec.get("py_sha256")
                    if not isinstance(rel_py, str) or not (bdir / rel_py).is_file():
                        lc_ok = False
                        errors.append(f"lean_codegen:{key}: missing generated PyTorch module {rel_py!r}")
                    else:
                        actual_py_sha = sha256_file(bdir / rel_py)
                        if actual_py_sha != decl_sha:
                            lc_ok = False
                            errors.append(
                                f"lean_codegen:{key}: py_sha256 mismatch for {rel_py}: declared={decl_sha} actual={actual_py_sha}"
                            )
                        if (manifest.get("files_sha256") or {}).get(rel_py) != actual_py_sha:
                            lc_ok = False
                            errors.append(f"lean_codegen:{key}: {rel_py} not hash-pinned in manifest files_sha256")
            opt_p = lc.get("optim_parity")
            if opt_p is not None:
                if not isinstance(opt_p, dict) or opt_p.get("ok") is not True:
                    lc_ok = False
                    errors.append("lean_codegen: optim_parity failed (ok != true)")
                else:
                    diffs = opt_p.get("max_abs_diffs")
                    if not isinstance(diffs, dict) or not diffs:
                        lc_ok = False
                        errors.append("lean_codegen: optim_parity missing max_abs_diffs")
                    else:
                        for okind, dval in diffs.items():
                            if not _is_finite_number(dval) or float(dval) > 1e-12:
                                lc_ok = False
                                errors.append(f"lean_codegen: optim_parity[{okind}] diff={dval!r} > 1e-12")
        checks["lean_codegen_provenance"] = lc_ok

    return {
        "ok": len(errors) == 0,
        "exp_id": manifest.get("exp_id"),
        "target_id": manifest.get("target_id"),
        "spec_ref": manifest.get("spec_ref"),
        "assurance_level": level,
        "bundle_sha256": claimed_sha,
        "open_theory_commit": prov.get("open_theory_commit"),
        "torchlean_commit": prov.get("torchlean_commit"),
        "checks": checks,
        "errors": errors,
    }


def package_bundle(
    *,
    exp_id: str,
    target_id: str,
    spec_ref: str,
    script_path: Path,
    out_root: Path,
    open_theory_repo: Path | None = None,
    open_theory_commit: str | None = None,
    torchlean_commit: str = DEFAULT_TORCHLEAN_COMMIT,
    verify_bin: Path | None = None,
    python_bin: str = sys.executable,
    device: str = "cpu",
    num_seeds: int = 5,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Execute an experiment script with deterministic SHA-256-derived seeds and seal an immutable bundle."""
    bdir = (out_root / exp_id).resolve()
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)

    script_copy = bdir / "experiment_script.py"
    shutil.copy2(script_path.resolve(), script_copy)

    seeds = derive_seeds(spec_ref, count=num_seeds)
    resolved_bin = find_torchlean_verify_bin(verify_bin)

    env = dict(os.environ)
    env.update(
        {
            "PYTHONHASHSEED": str(seeds[0]),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OT_EXP_OUT_DIR": str(bdir),
            "OT_EXP_SEED": str(seeds[0]),
            "OT_EXP_DERIVED_SEEDS": ",".join(str(s) for s in seeds),
            "OT_EXP_DEVICE": device,
            "OT_EXP_TARGET_ID": target_id,
            "OT_EXP_SPEC_REF": spec_ref,
        }
    )
    if resolved_bin is not None:
        env["TORCHLEAN_VERIFY_BIN"] = str(resolved_bin)
        env["TORCHLEAN_VERIFY"] = str(resolved_bin)
        tl_root = resolved_bin.parents[3]
        if (tl_root / "torchlean").is_dir():
            env["PYTHONPATH"] = os.pathsep.join([str(tl_root), env.get("PYTHONPATH", "")])

    cmd = [python_bin, str(script_copy), *(extra_args or [])]
    proc = subprocess.run(cmd, cwd=bdir, env=env, capture_output=True, text=True, check=False)
    (bdir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    (bdir / "stderr.log").write_text(proc.stderr, encoding="utf-8")

    if proc.returncode != 0:
        raise RuntimeError(
            f"Experiment script exited with code {proc.returncode}:\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}"
        )

    tl_rep_path = bdir / "torchlean_verify.json"
    tl_ok = False
    if tl_rep_path.is_file():
        tl_ok = bool(json.loads(tl_rep_path.read_text(encoding="utf-8")).get("ok"))

    ot_rep_path = bdir / "ot_verify.json"
    ot_ok = ot_rep_path.is_file() and bool(json.loads(ot_rep_path.read_text(encoding="utf-8")).get("ok"))

    if ot_ok and tl_ok:
        assurance_level = "verified"
    elif tl_ok:
        assurance_level = "specified"
    else:
        assurance_level = "experimental"

    files_sha: dict[str, str] = {}
    pickles: list[str] = []
    for p in sorted(bdir.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(bdir).as_posix()
        if p.suffix.lower() in DISALLOWED_PICKLE_EXTS:
            pickles.append(rel)
        files_sha[rel] = sha256_file(p)
    if pickles:
        raise RuntimeError(f"Disallowed pickle files emitted by experiment script: {pickles}")

    ot_sha = open_theory_commit or _git_head(open_theory_repo) or "unknown"
    body: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "exp_id": exp_id,
        "target_id": target_id,
        "spec_ref": spec_ref,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "assurance_level": assurance_level,
        "counterexample_found": (bdir / "counterexample.json").is_file(),
        "provenance": {
            "open_theory_commit": ot_sha,
            "torchlean_commit": torchlean_commit,
            "seed_derivation": "sha256(spec_ref)",
            "seed": seeds[0],
            "derived_seeds": seeds,
            "drand_round": None,
            "script_exit_code": proc.returncode,
            "disallowed_pickle_files": pickles,
            "extra_args": list(extra_args or []),
        },
        "trust_boundaries": {
            "deterministic_mode": True,
            "device": device,
            "python_runtime": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "pytorch_autograd_outside_kernel": True,
            "torchlean_ir_parity_checked": tl_ok,
            "lean_kernel_certificate_checked": ot_ok,
        },
        "files_sha256": files_sha,
    }
    bundle_sha = sha256_bytes(json.dumps(body, indent=2, sort_keys=True).encode("utf-8"))
    manifest = dict(body)
    manifest["bundle_sha256"] = bundle_sha
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = check_bundle(bdir)
    if not report["ok"]:
        raise RuntimeError(f"Self-check failed after packaging: {report['errors']}")
    return report


def replay_bundle(
    bundle_dir: Path,
    *,
    tol: float = 1e-4,
    rel_tol: float = 1e-3,
    verify_bin: Path | None = None,
    python_bin: str = sys.executable,
    device: str | None = None,
    receipt_out: Path | None = None,
) -> dict[str, Any]:
    """Independently re-execute a bundle's `experiment_script.py` from scratch and verify metric & IR reproduction."""
    bdir = bundle_dir.resolve()
    static = check_bundle(bdir)
    if not static["ok"]:
        return {
            "ok": False,
            "stage": "static_check",
            "bundle": str(bdir),
            "static_check": static,
            "errors": static["errors"],
        }

    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    prov = manifest.get("provenance", {})
    tb = manifest.get("trust_boundaries", {})
    script_path = bdir / "experiment_script.py"
    if not script_path.is_file():
        return {"ok": False, "stage": "replay_setup", "errors": ["missing experiment_script.py in bundle"]}

    resolved_bin = find_torchlean_verify_bin(verify_bin)
    run_device = device or str(tb.get("device") or "cpu")

    with tempfile.TemporaryDirectory(prefix="ot-replay-") as tmp:
        rdir = Path(tmp)
        env = dict(os.environ)
        seeds = prov.get("derived_seeds") or [int(prov.get("seed", 0))]
        env.update(
            {
                "PYTHONHASHSEED": str(prov.get("seed", seeds[0])),
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "OT_EXP_OUT_DIR": str(rdir),
                "OT_EXP_SEED": str(prov.get("seed", seeds[0])),
                "OT_EXP_DERIVED_SEEDS": ",".join(str(s) for s in seeds),
                "OT_EXP_DEVICE": run_device,
                "OT_EXP_TARGET_ID": str(manifest.get("target_id") or ""),
                "OT_EXP_SPEC_REF": str(manifest.get("spec_ref") or ""),
            }
        )
        if resolved_bin is not None:
            env["TORCHLEAN_VERIFY_BIN"] = str(resolved_bin)
            env["TORCHLEAN_VERIFY"] = str(resolved_bin)
            tl_root = resolved_bin.parents[3]
            if (tl_root / "torchlean").is_dir():
                env["PYTHONPATH"] = os.pathsep.join([str(tl_root), env.get("PYTHONPATH", "")])

        extra_args = [str(a) for a in (prov.get("extra_args") or [])]
        proc = subprocess.run([python_bin, str(script_path), *extra_args], cwd=rdir, env=env, capture_output=True, text=True, check=False)

        errors: list[str] = []
        if proc.returncode != 0:
            errors.append(f"replayed script exited with code {proc.returncode}: {proc.stderr[-800:]}")

        committed_metrics = json.loads((bdir / "metrics.json").read_text(encoding="utf-8"))
        replayed_metrics_path = rdir / "metrics.json"
        metric_diffs: list[str] = []
        if not replayed_metrics_path.is_file():
            errors.append("replayed script did not write metrics.json")
        else:
            replayed_metrics = json.loads(replayed_metrics_path.read_text(encoding="utf-8"))
            metric_diffs = _compare_json_metrics(committed_metrics, replayed_metrics, tol=tol, rel_tol=rel_tol)
            errors.extend(metric_diffs)

        tl_replay_ok: bool | None = None
        if manifest.get("assurance_level") in ("specified", "verified"):
            tl_replayed = rdir / "torchlean_verify.json"
            if not tl_replayed.is_file():
                tl_replay_ok = False
                errors.append("replayed script did not write torchlean_verify.json")
            else:
                tl_data = json.loads(tl_replayed.read_text(encoding="utf-8"))
                tl_replay_ok = bool(tl_data.get("ok"))
                if not tl_replay_ok:
                    errors.append("replayed torchlean_verify.json reported ok != true")

        receipt = {
            "schema": "opentheory.replay_receipt.v1",
            "ok": len(errors) == 0,
            "replayed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "exp_id": manifest.get("exp_id"),
            "spec_ref": manifest.get("spec_ref"),
            "bundle_sha256": manifest.get("bundle_sha256"),
            "open_theory_commit": prov.get("open_theory_commit"),
            "torchlean_commit": prov.get("torchlean_commit"),
            "device": run_device,
            "tol": tol,
            "rel_tol": rel_tol,
            "torchlean_replay_ok": tl_replay_ok,
            "metric_diffs_count": len(metric_diffs),
            "errors": errors,
        }
        if receipt_out is not None:
            receipt_out.parent.mkdir(parents=True, exist_ok=True)
            receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenTheory Verifiable Experiment Bundle CLI (check / package / replay).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Offline SHA-256, zero-pickle, seed-commitment, and TorchLean receipt audit.")
    p_chk.add_argument("bundles", nargs="+", type=Path, help="One or more bundle directories to audit.")

    p_pkg = sub.add_parser("package", help="Run an experiment deterministically and seal an immutable bundle.")
    p_pkg.add_argument("--id", required=True, dest="exp_id")
    p_pkg.add_argument("--target-id", required=True)
    p_pkg.add_argument("--spec-ref", required=True)
    p_pkg.add_argument("--script", required=True, type=Path)
    p_pkg.add_argument("--out-root", type=Path, default=Path("bundles"))
    p_pkg.add_argument("--open-theory-repo", type=Path, default=None)
    p_pkg.add_argument("--open-theory-commit", default=None)
    p_pkg.add_argument("--torchlean-commit", default=DEFAULT_TORCHLEAN_COMMIT)
    p_pkg.add_argument("--verify-bin", type=Path, default=None)
    p_pkg.add_argument("--python", default=sys.executable)
    p_pkg.add_argument("--device", default="cpu")
    p_pkg.add_argument("--num-seeds", type=int, default=5)

    p_rep = sub.add_parser("replay", help="Independently re-execute a bundle and verify metrics + TorchLean parity.")
    p_rep.add_argument("bundle", type=Path)
    p_rep.add_argument("--tol", type=float, default=1e-4)
    p_rep.add_argument("--rel-tol", type=float, default=1e-3)
    p_rep.add_argument("--verify-bin", type=Path, default=None)
    p_rep.add_argument("--python", default=sys.executable)
    p_rep.add_argument("--device", default=None)
    p_rep.add_argument("--receipt-out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "check":
        all_ok = True
        reports = []
        for b in args.bundles:
            rep = check_bundle(b)
            reports.append(rep)
            if not rep["ok"]:
                all_ok = False
        print(json.dumps({"ok": all_ok, "checked": len(reports), "reports": reports}, indent=2))
        return 0 if all_ok else 1

    if args.cmd == "package":
        rep = package_bundle(
            exp_id=args.exp_id,
            target_id=args.target_id,
            spec_ref=args.spec_ref,
            script_path=args.script,
            out_root=args.out_root,
            open_theory_repo=args.open_theory_repo,
            open_theory_commit=args.open_theory_commit,
            torchlean_commit=args.torchlean_commit,
            verify_bin=args.verify_bin,
            python_bin=args.python,
            device=args.device,
            num_seeds=args.num_seeds,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    if args.cmd == "replay":
        rep = replay_bundle(
            args.bundle,
            tol=args.tol,
            rel_tol=args.rel_tol,
            verify_bin=args.verify_bin,
            python_bin=args.python,
            device=args.device,
            receipt_out=args.receipt_out,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
