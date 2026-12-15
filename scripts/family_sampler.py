#!/usr/bin/env python3
"""Deterministic Region-Fuzzing & 4-Pillar Empirical Coverage Helpers for OpenTheory.

Provides non-cherry-pickable, SHA-256(spec_ref)-seeded sampling across a Lean
theorem family's entire valid region `R`, distributional tightness summaries,
drop-one boundary stress receipts, and out-of-range scale extrapolation receipts.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Sequence


def derive_family_rng(spec_ref: str, tag: str = "region") -> random.Random:
    """Return a deterministic RNG seeded strictly from SHA-256(spec_ref, tag)."""
    if not spec_ref.strip():
        raise ValueError("spec_ref must be non-empty")
    digest = hashlib.sha256(f"opentheory-family-v1:{spec_ref}:{tag}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return random.Random(seed)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot compute quantile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_tightness_distribution(
    ratios: Sequence[float],
    *,
    bound_direction: str = "upper",
    violations: int = 0,
) -> dict[str, Any]:
    """Compute exact (min, median, p95, max, worst_case) over all sampled region draws."""
    vals = sorted(float(r) for r in ratios)
    if not vals:
        raise ValueError("ratios must be non-empty")
    if any(math.isnan(v) or math.isinf(v) for v in vals):
        raise ValueError("ratios must be finite numbers")
    is_lower = bound_direction == "lower"
    worst = vals[0] if is_lower else vals[-1]
    p95 = _quantile(vals, 0.05 if is_lower else 0.95)
    return {
        "n_draws": len(vals),
        "violations": int(violations),
        "bound_direction": bound_direction,
        "min": round(vals[0], 6),
        "median": round(_quantile(vals, 0.50), 6),
        "p95": round(p95, 6),
        "max": round(vals[-1], 6),
        "worst_case": round(worst, 6),
    }


def make_family_sampling_receipt(
    *,
    spec_ref: str,
    n_region_draws: int,
    n_seeds: int,
    ratios: Sequence[float] | None = None,
    violations: int = 0,
    bound_direction: str = "upper",
    boundary_probes: Sequence[dict[str, Any]] = (),
    extrapolation_probes: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build a canonical 4-pillar `family_sampling` receipt audited by `verify_bundle.py`."""
    receipt: dict[str, Any] = {
        "protocol": "opentheory.family_sampling.v1",
        "seed_derivation": "sha256(spec_ref)",
        "spec_ref": spec_ref,
        "n_region_draws": int(n_region_draws),
        "n_seeds": int(n_seeds),
        "violations": int(violations),
        "boundary_probes": list(boundary_probes),
        "extrapolation_probes": list(extrapolation_probes),
    }
    if ratios is not None and len(ratios) > 0:
        receipt["tightness_distribution"] = summarize_tightness_distribution(
            ratios, bound_direction=bound_direction, violations=violations
        )
    return receipt
