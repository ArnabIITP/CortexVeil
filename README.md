# CortexVeil - On-Device EEG Privacy Firewall & `.ncc` Consent Runtime

**CortexVeil** is a pure-software, on-device EEG signal sanitization runtime and cryptographic consent wrapper that sits between any EEG headset/stream and downstream Brain–Computer Interface (BCI) applications or BIDS archives.

Raw scalp EEG exposes persistent biometric identity (**99.14% top-1 accuracy** across **109 subjects** on held-out runs, vs. `0.92%` random chance) even after DC removal, `1–50 Hz` bandpass filtering, Common Average Referencing (CAR), and per-channel z-scoring. CortexVeil strips subject-identifying biomarkers locally on CPU in **< 1 ms per 4 s window** (`FP32` / `INT8` ONNX) while preserving motor-imagery intent and binding machine-readable permissions, expiries, and cryptographic revocation hashes into **BIDS-compatible** `.ncc` sidecars.

---

## System Architecture

```mermaid
flowchart LR
    H["EEG Headset / EDF Stream\n(64 ch @ 160 Hz)"] --> P["Local Preprocessing\n(1-50 Hz Butterworth + CAR + Norm)"]
    P --> G{"Ed25519 .ncc Consent Gate\n(Sig + Expiry + CRL + Scope + ONNX SHA-256)"}
    K["Subject Wallet\n(Ed25519 Key + Secret Revocation Preimage)"] --> G
    C["Revocation Registry\n(Preimage Reveal / Signed CRL)"] --> G
    G -- "Revoked / Expired / Out-of-Scope" --> X["Fail-Closed Block\n(NCCRevokedError / NCCScopeError)"]
    G -- "Authorized & Pinned" --> S["SignalSanitizer ONNX Runtime\n(< 1 ms CPU · FP32 or INT8)"]

    subgraph Sanitizer["SignalSanitizer Pipeline (17.8k params)"]
        direction LR
        F1["Task FIR Filter Bank\n(1.5-7.5, 7.5-13.5, 13.5-31 Hz)"] --> F2["Motor Subspace Projection\n(64 -> 16 -> 64)"]
        F2 --> F3["Adversarial Temporal Filter\n(2x Depthwise-Separable ResBlocks)"]
        F3 --> F4["Per-Channel Z-Score\nOutput"]
    end

    S --> Sanitizer
    Sanitizer --> D1["Downstream BCI / AAC Decoder\n(Left/Right & 4-Class Motor Imagery)"]
    Sanitizer --> D2["BIDS-EEG Archive\n(_eeg.edf + _eeg.json + _eeg.ncc)"]
    Sanitizer -. "Blocked Biometrics" .-> A["109-Subject Attacker\n(99.14% -> 0.65% Frozen / 8.51% Adaptive)"]
```

### Core Guarantees
1. **Sub-20 ms On-Device Sanitization**: `SignalSanitizer` exports cleanly to both **FP32 ONNX** (`0.57 ms` mean @ 8 threads, `75.14 KB`) and **INT8 `QOperator` ONNX** (`0.91 ms` mean @ 4 threads, `74.84 KB`). Grouping depthwise FIR filters in FP32 while quantizing all dense `group=1` spatial/pointwise layers avoids ONNX Runtime CPU's unvectorized grouped `QLinearConv` bottleneck (`23–47 ms` → `0.91 ms`).
2. **Biometric Erasure Against Frozen & Adaptive Attackers**: Trained via min-max alternating optimization against both a frozen `99.14%` attacker and a continuously adapting `EEGNet` attacker (`uniform KL` + subject-centroid collapse), reducing frozen re-identification to **`0.65%–0.71%`** (chance `0.92%`) and a 30-epoch freshly retrained adaptive attacker from `99.14%` down to **`8.51%`** (median `5.00%`, `0/109` subjects ≥ `90%`).
3. **Open `.ncc` (Neural Consent Container) BIDS Sidecar**: Formal Draft 2020-12 JSON Schema ([`spec/ncc-v1.0.0.schema.json`](spec/ncc-v1.0.0.schema.json)) and normative specification ([`spec/NCC_SPEC.md`](spec/NCC_SPEC.md)) providing domain-separated Ed25519 signatures (`NCC-JCS-v1`), permitted-task allow-lists, prohibited-use guardrails, UTC expiry windows, SHA-256 ONNX & BIDS recording pinning, and commit-reveal `SHA-256(nonce)` revocation hashes.

---

## Verified Benchmarks (PhysioNet EEGMMIDB · 109 Subjects)

All evaluations use strictly held-out recording runs (**Runs 12 & 14**) or subject-disjoint splits (**87 / 11 / 11 subjects**) with per-window, per-channel z-scoring (`4.0 s` / `640`-sample windows @ `160.0 Hz`, `1.0–50.0 Hz` bandpass + CAR, 36 `128 Hz` files from `S088`, `S092`, `S100` resampled cleanly).

### 1. Biometric Privacy vs. Motor-Imagery Utility

| Benchmark | Classes | Chance | Raw Baseline | PyTorch Sanitized | FP32 ONNX (Frozen) | INT8 ONNX (Frozen) | Adaptive / Retrained (30 ep) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `subject_id_all_to_mi` (`109` subj) | 109 | 0.92% | **99.14%** | 0.73% | 0.71% | 0.65% | **8.51%** (median 5.00%) |
| `subject_id_mi_only` (`109` subj) | 109 | 0.92% | **97.10%** | 0.92% | 0.92% | 0.92% | N/A |
| `mi_2class_run_disjoint` (L vs R) | 2 | 50.00% | **76.59%** | 66.22% | 66.22% | 66.16% | **73.48%** |
| `mi_4class_run_disjoint` (4-Class) | 4 | 25.00% | **55.27%** | 36.49% | 36.49% | 36.37% | **41.52%** |
| `mi_2class_cross_subject` (`11` subj) | 2 | 50.00% | **76.97%** | 69.09% | 69.09% | 69.70% | N/A |
| `mi_4class_cross_subject` (`11` subj) | 4 | 25.00% | **53.53%** | 34.34% | 34.34% | 34.54% | N/A |

> **Audit notes**: Frozen `subject_id_mi_only` reads `0.92%` (`1/109`) top-1 accuracy with `1/109` subjects >= `90%` (`macro_f1 = 0.00017`) because its predictions collapse onto a single subject class rather than retaining per-user discriminability, whereas `subject_id_all_to_mi` (`0.65%` INT8 / `0.71%` FP32) achieves `0/109` subjects >= `90%` (`max = 16.67%`) and holds to `8.51%` under a 30-epoch retrained auditor. Spectrally, suppressing `7.5–13.5 Hz` Mu/IAPF (`-32.18 dB`) strips identity-bearing alpha peaks while retaining `73.48%` adapted 2-class lateralized decoding, creating an intentional accuracy tradeoff on 4-class Fists-vs-Feet (`55.27%` -> `36.37%` frozen / `41.52%` adapted) that depends more strongly on sensorimotor Mu rhythms.

### 2. ONNX CPU Inference Latency (`(1, 64, 640)` window, 300 iterations)

| Artifact | Size | Threads | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Cosine vs PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `outputs/onnx/sanitizer_fp32.onnx` | 75.14 KB | 1 | 1.596 | 1.410 | 2.511 | 3.151 | `1.000000` |
| `outputs/onnx/sanitizer_fp32.onnx` | 75.14 KB | 4 | 0.907 | 0.635 | 1.440 | 5.024 | `1.000000` |
| `outputs/onnx/sanitizer_fp32.onnx` | 75.14 KB | 8 | **0.570** | 0.517 | 0.781 | **1.004** | `1.000000` |
| `outputs/onnx/sanitizer_int8.onnx` | 74.84 KB | 1 | 1.911 | 1.720 | 2.940 | 3.395 | `0.998058` |
| `outputs/onnx/sanitizer_int8.onnx` | 74.84 KB | 4 | **0.909** | 0.877 | 1.088 | **1.294** | `0.998058` |
| `outputs/onnx/sanitizer_int8.onnx` | 74.84 KB | 8 | 0.918 | 0.860 | 1.316 | 1.603 | `0.998058` |

### 3. Welch PSD Spectral Attenuation (Raw vs. Sanitized)

| Frequency Band | Raw Power | Sanitized Power | Change (dB) | Role |
|---|---:|---:|---:|---|
| `1.0–7.5 Hz` (Delta/Theta/MRCP) | 0.462739 | 0.656152 | **+1.52 dB** | Retains low-freq motor cortical potentials |
| `7.5–13.5 Hz` (Mu / IAPF) | 0.167803 | 0.000102 | **-32.18 dB** | Strips individual alpha-peak biometrics |
| `13.5–31.0 Hz` (Beta) | 0.178981 | 0.008845 | **-13.06 dB** | Preserves attenuated sensorimotor beta |
| `31.0–50.0 Hz` (Gamma / EMG) | 0.074546 | 0.000037 | **-33.04 dB** | Eliminates cranial muscle & gamma prints |

---

## Quickstart

### 1. Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
```

### 2. Launch Interactive Streamlit Dashboard
```powershell
# PowerShell
.\scripts\run_dashboard.ps1
# Or directly:
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```
Open `http://127.0.0.1:8501` to pick any PhysioNet subject (`S001`–`S109`, or the bundled `S001`/`S004`/`S015` Run 12 & 14 demo subset on a fresh clone without `signals.dat`) or upload a 64-channel `.edf` file, toggle the privacy firewall (`OFF` ↔ `INT8 ONNX` ↔ `FP32 ONNX`), inspect live waveforms/PSD/attacker collapse, trigger preimage or Ed25519 revocations, and export verified BIDS derivatives.

### 3. Reproduce Everything End-to-End
```powershell
# Inspect full ordered pipeline without executing:
.venv\Scripts\python.exe scripts\reproduce_all.py --dry-run

# Run full pipeline (109-subject download -> preprocess -> baselines -> sanitizer -> ONNX -> eval -> BIDS demo -> pytest):
.\scripts\run_reproduce.ps1

# Or run specific stages (e.g., after data is cached):
.venv\Scripts\python.exe scripts\reproduce_all.py --stages eval_and_export_onnx report bids_demo tests
```

### 4. `cortexveil` `.ncc` Consent & BIDS CLI
```powershell
# Sanitize a raw EDF recording locally via ONNX and export BIDS + signed .ncc sidecar
.venv\Scripts\python.exe -m src.ncc.cli sanitize `
  --edf data\mne_data\MNE-eegbci-data\files\eegmmidb\1.0.0\S001\S001R12.edf `
  --priv-key outputs\bids_demo\_keys\sub-001.ed25519.pem `
  --out-dir outputs\bids_cli_out `
  --tasks motor_imagery:left_right

# Run end-to-end S001 INT8 ONNX + BIDS export + preimage revocation demo
.venv\Scripts\python.exe -m src.ncc.cli demo-bids

# Verify a BIDS derivative recording against its .ncc sidecar, CRL, and ONNX binary
.venv\Scripts\python.exe -m src.ncc.cli verify `
  --ncc outputs\bids_demo\sub-001\eeg\sub-001_task-motorimagery_run-12_desc-sanitized_eeg.ncc `
  --task motor_imagery:left_right `
  --crl outputs\bids_demo\crl.json `
  --onnx outputs\onnx\sanitizer_int8.onnx `
  --bids
```
*(After `pip install -e .`, the `cortexveil` console command is available directly: `cortexveil sanitize`, `cortexveil sign`, `cortexveil verify`, `cortexveil revoke`.)*

### 5. Run Test Suite
```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## Repository Structure

```text
├── app.py                              # Interactive Streamlit dashboard UI
├── LICENSE                             # Apache-2.0 License
├── pyproject.toml / requirements.txt   # Packaging, CLI entry point & dependencies
├── data/demo/                          # Bundled held-out Run 12 & 14 subset (~5.65 MB .npz)
├── spec/
│   ├── NCC_SPEC.md                     # Open .ncc v1.0.0 BIDS sidecar specification
│   └── ncc-v1.0.0.schema.json          # Draft 2020-12 JSON Schema for .ncc manifests
├── src/
│   ├── config.py                       # Workspace paths & sandbox-safe MNE environment setup
│   ├── ingest.py                       # Concurrent 109-subject PhysioNet EEGMMIDB downloader & audit
│   ├── preprocess.py                   # 160 Hz resampling, 1-50 Hz Butterworth + CAR, memmap cache
│   ├── dataset.py                      # Run-disjoint & cross-subject split builders + normalization
│   ├── trainer.py                      # Sharded float16 sequential trainer & evaluator
│   ├── train_subject_id.py             # Baseline 109-subject EEGNet attacker training
│   ├── train_mi_utility.py             # Baseline 2-class & 4-class EEGNet MI utility training
│   ├── evaluate_benchmarks.py          # Baseline leakage & latency report aggregator
│   ├── train_sanitizer.py              # Min-max adversarial training of SignalSanitizer
│   ├── export_onnx.py                  # FP32 & selective INT8 QOperator ONNX export + CPU benchmarks
│   ├── eval_sanitizer.py               # Frozen + 30-epoch adaptive evaluation & PSD analysis
│   ├── dashboard_backend.py            # Live inference, EDF upload parser & .ncc gating engine
│   ├── models/
│   │   ├── eegnet.py                   # EEGNet (Lawhern et al., 2018) with max-norm constraints
│   │   └── sanitizer.py                # SignalSanitizer (FIR bank + motor projection + adv filter)
│   └── ncc/
│       ├── crypto.py                   # Ed25519 keygen, NCC-JCS-v1 canonical signing & verification
│       ├── schema.py                   # JSON Schema validator, expiry checks & manifest issuer
│       ├── revocation.py               # Preimage-reveal & Ed25519-signed Consent Revocation List
│       ├── runtime.py                  # ConsentedSanitizerRuntime (ONNX hash pinning & chunk gate)
│       ├── bids.py                     # BIDS-EEG EDF/JSON/TSV exporter & integrity verifier
│       └── cli.py                      # .ncc CLI (`keygen`, `issue`, `verify`, `revoke`, `demo-bids`)
├── scripts/
│   ├── reproduce_all.py                # Cross-platform stage-selectable pipeline orchestrator
│   ├── run_reproduce.ps1               # PowerShell wrapper for reproducible pipeline
│   ├── run_dashboard.ps1               # PowerShell wrapper to launch Streamlit dashboard
│   ├── generate_sanitizer_report.py    # Markdown summary report generator
│   ├── inspect_subject.py              # Single-subject EDF metadata inspector
│   └── probe_priors.py                 # Spectral bandpass / motor-strip ablation diagnostic
├── outputs/
│   ├── checkpoints/                    # Trained EEGNet & SignalSanitizer .pt weights
│   ├── onnx/                           # Exported sanitizer_fp32.onnx & sanitizer_int8.onnx
│   └── reports/                        # JSON & Markdown benchmark reports
└── tests/
    ├── test_pipeline.py                # EEGNet, preprocessing, split disjointness, ONNX latency tests
    ├── test_ncc.py                     # Ed25519 tamper, expiry, scope, revocation & BIDS tests
    ├── test_dashboard.py               # Dashboard backend, EDF upload & consent gate tests
    └── test_app_ui.py                  # Streamlit AppTest UI interaction & revocation flow tests
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
