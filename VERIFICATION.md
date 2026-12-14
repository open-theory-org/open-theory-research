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
