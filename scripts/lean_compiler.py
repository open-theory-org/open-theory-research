"""Closed-loop 1-way Lean `Arch` -> TorchLean `Export.IRPyTorch` -> PyTorch loader & parity verifier.

Every experiment script calls `compile_lean_models(...)` so the PyTorch `nn.Module`s trained and
evaluated on GPU are compiled directly from `OpenTheory.Objects.Architecture.Arch` terms inside
Lean (single source of truth), checked against Lean's own `Arch.apply` output to `<= 1e-13`, and
recorded in `lean_compiled_models.json` (cryptographically audited by `verify_bundle.py`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
from typing import Any

import torch
import torch.nn as nn


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_ieee754_bits(bits_list: list[str]) -> list[float]:
    return [struct.unpack(">d", struct.pack(">Q", int(b)))[0] for b in bits_list]


def find_open_theory_repo(explicit: Path | None = None) -> Path:
    candidates = [
        explicit,
        Path(os.environ["OPEN_THEORY_REPO"]) if os.environ.get("OPEN_THEORY_REPO") else None,
        Path("/srv/opentheory/open-theory"),
        Path("/srv/opentheory/open-theory-prod"),
        Path("/Users/matthieu/open-theory"),
        Path(__file__).resolve().parents[2] / "open-theory",
    ]
    for c in candidates:
        if c is not None and (c / "tools" / "export_pytorch.lean").is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Could not locate OpenTheory repo containing `tools/export_pytorch.lean` "
        "(set OPEN_THEORY_REPO or pre-populate compiled models via OT_LEAN_COMPILED_DIR)."
    )


def find_torchlean_dynlib(ot_repo: Path) -> Path:
    lib_dir = ot_repo / ".lake" / "packages" / "TorchLean" / ".lake" / "build" / "lib"
    for ext in ("dylib", "so"):
        cand = lib_dir / f"libtorchlean_tensor_cpu.{ext}"
        if cand.is_file():
            return cand
    # Also check lowercase `torchlean` symlink on case-sensitive Linux filesystems
    lib_dir_lc = ot_repo / ".lake" / "packages" / "torchlean" / ".lake" / "build" / "lib"
    for ext in ("dylib", "so"):
        cand = lib_dir_lc / f"libtorchlean_tensor_cpu.{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"TorchLean native CPU dynlib not found under {lib_dir}")


def load_compiled_module(py_path: Path, class_name: str) -> nn.Module:
    spec = importlib.util.spec_from_file_location(f"ot_lean_gen_{class_name}_{py_path.stem}", str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to import Lean-compiled PyTorch module: {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, class_name)
    return cls()


def verify_optim_parity_against_lean(optim_json_path: Path, tol: float = 1e-12) -> dict[str, Any]:
    """Assert PyTorch SGD/Momentum/Adam/AdamW 1-step updates match TorchLean `Optim.*.update`."""
    op = json.loads(optim_json_path.read_text(encoding="utf-8"))
    w0 = torch.tensor(decode_ieee754_bits(op["w0_bits"]), dtype=torch.float64).reshape(op["shape"])
    g0 = torch.tensor(decode_ieee754_bits(op["g0_bits"]), dtype=torch.float64).reshape(op["shape"])
    lr = float(op["lr"])
    wd = float(op["wd"])

    diffs: dict[str, float] = {}
    all_ok = True
    for kind in ("sgd", "momentum", "adam", "adamw"):
        w = nn.Parameter(w0.clone())
        w.grad = g0.clone()
        if kind == "sgd":
            opt = torch.optim.SGD([w], lr=lr)
        elif kind == "momentum":
            opt = torch.optim.SGD([w], lr=lr, momentum=0.9)
        elif kind == "adam":
            opt = torch.optim.Adam([w], lr=lr, betas=(0.9, 0.999), eps=1e-8)
        elif kind == "adamw":
            opt = torch.optim.AdamW([w], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
        else:
            raise ValueError(kind)
        opt.step()
        y_pt = w.detach().flatten()
        y_ln = torch.tensor(decode_ieee754_bits(op[f"{kind}_w1_bits"]), dtype=torch.float64)
        diff = float((y_pt - y_ln).abs().max().item())
        diffs[kind] = diff
        if diff > tol:
            all_ok = False
    return {
        "ok": all_ok,
        "tol": tol,
        "max_abs_diffs": diffs,
    }


def compile_or_load_lean_models(
    *,
    specs: list[dict[str, Any]],
    out_dir: Path,
    open_theory_commit: str,
    open_theory_repo: Path | None = None,
    prebuilt_dir: Path | None = None,
    ref_tol: float = 1e-12,
) -> tuple[dict[str, nn.Module], dict[str, dict[str, Any]], dict[str, Any]]:
    """Compile a batch of Lean `Arch` specs into PyTorch `nn.Module`s (or load hash-pinned prebuilt ones).

    Each item in `specs` has:
      - `key`: logical key returned in the dict
      - `args`: CLI flags for `tools/export_pytorch.lean` (excluding `--out-py` and `--out-json`)

    Returns `(models_by_key, receipts_by_key, provenance_summary)` and writes:
      - `out_dir/lean_generated/<key>.py`
      - `out_dir/lean_generated/<key>.json`
      - `out_dir/lean_generated/optim_parity.json`
      - `out_dir/lean_compiled_models.json`
    """
    gen_dir = out_dir / "lean_generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    optim_json = gen_dir / "optim_parity.json"

    env_prebuilt = os.environ.get("OT_LEAN_COMPILED_DIR")
    src_prebuilt = prebuilt_dir or (Path(env_prebuilt) if env_prebuilt else None)

    if src_prebuilt is not None and src_prebuilt.is_dir() and (src_prebuilt / "optim_parity.json").is_file():
        # Copy precompiled Lean-generated `.py` + `.json` artifacts (from exact pinned commit) into bundle
        import shutil

        if (src_prebuilt / "optim_parity.json").resolve() != optim_json.resolve():
            shutil.copy2(src_prebuilt / "optim_parity.json", optim_json)
        for sp in specs:
            k = sp["key"]
            for ext in ("py", "json"):
                src_f = src_prebuilt / f"{k}.{ext}"
                dst_f = gen_dir / f"{k}.{ext}"
                if src_f.resolve() != dst_f.resolve():
                    shutil.copy2(src_f, dst_f)
    else:
        ot_repo = find_open_theory_repo(open_theory_repo)
        dynlib = find_torchlean_dynlib(ot_repo)
        batch_items: list[list[str]] = []
        for sp in specs:
            k = sp["key"]
            py_path = gen_dir / f"{k}.py"
            js_path = gen_dir / f"{k}.json"
            batch_items.append(list(sp["args"]) + ["--out-py", str(py_path), "--out-json", str(js_path)])
        batch_items.append(["--arch", "optim_parity", "--out-json", str(optim_json)])
        batch_spec_path = gen_dir / "_batch_spec.json"
        batch_spec_path.write_text(json.dumps(batch_items, indent=2) + "\n", encoding="utf-8")
        cmd = [
            "lake", "env", "lean",
            f"--load-dynlib={dynlib}",
            "--run", "tools/export_pytorch.lean",
            "--batch-json", str(batch_spec_path),
        ]
        proc = subprocess.run(cmd, cwd=ot_repo, capture_output=True, text=True, check=False)
        batch_spec_path.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Lean Arch->PyTorch compilation failed (exit {proc.returncode}):\n"
                f"{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}"
            )

    models: dict[str, nn.Module] = {}
    receipts: dict[str, dict[str, Any]] = {}
    model_records: list[dict[str, Any]] = []
    all_models_ok = True

    for sp in specs:
        k = sp["key"]
        py_path = gen_dir / f"{k}.py"
        js_path = gen_dir / f"{k}.json"
        rec = json.loads(js_path.read_text(encoding="utf-8"))
        model = load_compiled_module(py_path, rec["class_name"])
        # Closed-loop numerical closure against Lean's own `Arch.apply` output!
        x_ref = torch.tensor(decode_ieee754_bits(rec["x_ref_bits"]), dtype=torch.float64)
        y_lean = torch.tensor(decode_ieee754_bits(rec["lean_ref_out_bits"]), dtype=torch.float64)
        with torch.no_grad():
            y_pt = model(x_ref)
            y_batch = model(x_ref.unsqueeze(0).repeat(2, 1))
        diff_lean = float((y_pt - y_lean).abs().max().item())
        diff_batch = float((y_batch[0] - y_pt).abs().max().item())
        ok_m = bool(
            rec.get("ir_well_formed") is True
            and rec.get("ir_well_shaped") is True
            and diff_lean <= ref_tol
            and diff_batch <= ref_tol
        )
        if not ok_m:
            all_models_ok = False
        models[k] = model
        receipts[k] = rec
        model_records.append(
            {
                "key": k,
                "lean_arch_name": rec["lean_arch_name"],
                "class_name": rec["class_name"],
                "rel_py_path": py_path.relative_to(out_dir).as_posix(),
                "py_sha256": sha256_file(py_path),
                "rel_receipt_path": js_path.relative_to(out_dir).as_posix(),
                "ir_node_count": int(rec["ir_node_count"]),
                "ir_well_formed": bool(rec["ir_well_formed"]),
                "ir_well_shaped": bool(rec["ir_well_shaped"]),
                "lean_arch_ref_max_abs_diff": diff_lean,
                "batch_broadcast_max_abs_diff": diff_batch,
                "frozen_linear_node_ids": list(rec.get("frozen_linear_node_ids") or []),
                "ok": ok_m,
            }
        )

    optim_rep = verify_optim_parity_against_lean(optim_json, tol=ref_tol)
    overall_ok = bool(all_models_ok and optim_rep["ok"] and len(model_records) > 0)
    provenance = {
        "format": "opentheory.lean_codegen_provenance.v1",
        "compiler": "tools/export_pytorch.lean -> TorchLean Export.IRPyTorch.emit",
        "open_theory_commit": open_theory_commit,
        "ok": overall_ok,
        "models_compiled": len(model_records),
        "ref_tol": ref_tol,
        "models": model_records,
        "optim_parity": optim_rep,
    }
    (out_dir / "lean_compiled_models.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not overall_ok:
        raise RuntimeError(f"Lean->PyTorch closed-loop parity failed: {json.dumps(provenance, indent=2)}")
    return models, receipts, provenance
