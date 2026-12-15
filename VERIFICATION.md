# Third-Party Verification Guide (End-to-End OpenTheory Chain)

Any independent third party can audit **both** our formal Lean 4 theorems and our real PyTorch + TorchLean empirical validation bundles — with zero trust in our local machines or GCP VMs — in **3 commands**:

## 1. Verify the Formal Mathematics (Lean 4 Kernel + 6-Checker Comparator)
In [`open-theory-org/open-theory`](https://github.com/open-theory-org/open-theory):
```bash
lake build OpenTheory audit_axioms certify_atlas
lake exe audit_axioms             # strictly {propext, Classical.choice, Quot.sound}, 0 sorryAx
lake exe certify_atlas --check    # deterministic 3-zoom Atlas certification
```
Every commit on `main` is also independently replayed by GitHub CI's sandboxed 6-checker `--paranoid` Comparator.

## 2. Verify Cryptographic Provenance (GitHub SLSA / Sigstore Public Rekor Log)
Verify that a bundle's `manifest.json`, `metrics.json`, and `torchlean_verify.json` were independently replayed and signed on a clean GitHub-hosted runner (cannot be forged or backdated by authors or agents):
```bash
gh attestation verify bundles/flagship-predictive-bridge-v1/manifest.json \
  --repo open-theory-org/open-theory-research
```

## 3. Independently Audit & Replay Locally (Offline Integrity + PyTorch + TorchLean IR Parity)
Offline SHA-256, zero-pickle, deterministic `SHA-256(spec_ref)` seed-commitment, and assurance-honesty check (Python stdlib only):
```bash
python3 scripts/verify_bundle.py check bundles/flagship-predictive-bridge-v1
```
Full clean-room replay (re-runs `experiment_script.py` + Lean `torchlean.verify` IR checker from scratch and compares every metric):
```bash
TORCHLEAN_VERIFY_BIN=/path/to/TorchLean/.lake/build/bin/verify \
  python3 scripts/verify_bundle.py replay bundles/flagship-predictive-bridge-v1
```

## What Each Layer Guarantees
| Threat | Closed By |
| :--- | :--- |
| Invalid proof / hidden axiom / `sorry` | Lean 4 kernel + `audit_axioms` + 6-checker `--paranoid` Comparator |
| Post-hoc edited metrics or fake `torchlean.verify` output | GitHub Actions clean-runner replay + Sigstore SLSA OIDC attestation (`gh attestation verify`) |
| PyTorch architecture ≠ Lean theorem object | `torchlean.verify` (`structure`, `types`, bitwise `dyadic` `compare = 0.0`) inside the attested replay |
| Seed cherry-picking | Deterministic `derive_seeds(spec_ref)` (`SHA-256("opentheory-seed-v1:" + spec_ref + ":" + i)`) |
| Pickle code-execution smuggling | Zero-pickle gate rejecting `.pt/.pth/.pkl/.pickle/.ckpt` (weights stored strictly as JSON lists) |
| Degenerate / trivial test script | Short readable `experiment_script.py` snapshotted verbatim inside every bundle |
| Hand-picked easy grid points or hidden violations | 4-pillar `family_sampling` audit (`scripts/family_sampler.py` + `verify_bundle.py`) |

---

## 4. 4-Pillar Randomized Family-Sampling & Blind Optimal-Design Protocol

Fixed 3-point grids (`T ∈ {16, 64, 256}`) can mask fragile pockets of a theorem family `R`. Every new CUDA bundle that validates a predictive theorem or gates a `SEALED_OPTIMAL` rung must include a `family_sampling` receipt generated via `scripts/family_sampler.py` and audited mechanically by `scripts/verify_bundle.py`:

1. **SHA-256 Region Fuzzing (`n_region_draws >= 20`, minimum gate `>= 10`):**
   - Randomly sample `(architecture, depth, width, T, lr, wd, data_params)` across the theorem's entire valid region `R` (including non-power-of-2 dimensions and corner regimes) using `derive_family_rng(spec_ref, tag)` seeded strictly from `SHA-256("opentheory-family-v1:" + spec_ref + ":" + tag)`.
2. **Full Tightness Distribution (`0` violations):**
   - Report `(min, median, p95, max, worst_case)` across all sampled region draws and derived seeds.
   - `verify_bundle.py` rejects any bundle claiming `bound_satisfied = true` with `violations > 0`, invalid quantile ordering, or a finding `tightness_ratio` that disguises a median as `worst_case`.
   - Sealing a rung as `SEALED_OPTIMAL` requires `worst_case <= 3.0` (or explicit auto-queued tightening when loose).
3. **Drop-One Boundary Stress Probes (`boundary_probes`):**
   - Sample points just **outside** `R` (dropping one theorem hypothesis at a time, e.g., `wd > 1/Λ`, `L = 1`, non-smooth activation) to verify empirical boundary sharpness in real PyTorch.
4. **Out-of-Range Scale Extrapolation (`extrapolation_probes`):**
   - Draw `2×–4×` larger scale probes from the same `SHA-256(spec_ref)` stream to verify that the proved asymptotic scaling exponent holds out-of-range rather than merely fitting a small-scale constant.

### Blind Zero-Shot Oracle Test (for Certified Optimal Design)
For rungs that unlock **Certified Optimal Design** (starting with sealed `L0.1` ModArith and `L0.2` AlgebraicGroups), bundles additionally draw `>= 20` unseen `(data_params, budget/error constraints)` instances from `SHA-256(spec_ref)`, predict the winning `(arch*, width*, opt*, lr*, wd*, steps*)` **before training**, run all competing families on CUDA, and record empirical selection regret vs. the brute-force empirical oracle.

## 5. Closed-Loop 1-Way Lean → PyTorch → CUDA → Lean Provenance (`lean_compiled_models.json`)

To eliminate any manual Lean-to-Python architecture translation gap, verifiable bundles compile theorem architectures **directly from Lean** via `open-theory/tools/export_pytorch.lean` → TorchLean `Export.IRPyTorch.emit` (`scripts/lean_compiler.py`):

1. **Single source of truth (`Lean → PyTorch`):** `tools/export_pytorch.lean` lowers `OpenTheory.Objects.Architecture.Arch` terms into TorchLean `NN.IR.Graph`, validates `checkWellFormed` + `checkShapes`, evaluates `Arch.apply` inside Lean on `x_ref`, and emits exact IEEE-754 hex-weight PyTorch `nn.Module`s under `lean_generated/*.py`.
2. **Closed-loop numerical closure:** Before GPU training, Python asserts `‖model(x_ref) - lean_ref_out‖_∞ <= 1e-12` against the exact 64-bit IEEE-754 Lean output, and asserts PyTorch `SGD`/`Momentum`/`Adam`/`AdamW` 1-step updates match TorchLean `Optim.*.update` (`<= 1e-12`).
3. **Round-trip IR verification (`PyTorch → Lean`):** `torchlean.verify` re-checks the compiled/trained module back against Lean IR (`structure`, `types`, `compare`).
4. **Cryptographic audit (`verify_bundle.py check`):** When `lean_compiled_models.json` is present, `verify_bundle.py` verifies `open_theory_commit` equality with `manifest.json`, `ir_well_formed` & `ir_well_shaped`, `lean_arch_ref_max_abs_diff <= 1e-12`, `optim_parity <= 1e-12`, and exact `SHA-256` matching of every generated `.py` file inside `manifest.json`.
