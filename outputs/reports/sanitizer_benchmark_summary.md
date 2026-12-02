# SignalSanitizer: Adversarial + Spectral/Spatial EEG Sanitization & ONNX Benchmark

## 1. ONNX Export, Parity & CPU Latency (`(1, 64, 640)` window, 300 iterations)

- **FP32 ONNX**: `D:\mozilla\outputs\onnx\sanitizer_fp32.onnx` (75.14 KB)
- **INT8 ONNX (`QOperator` dense Conv INT8 + FP32 grouped FIR)**: `D:\mozilla\outputs\onnx\sanitizer_int8.onnx` (74.84 KB)
- **Parity (FP32 vs PyTorch)**: Cosine Sim = `1.0`, RMSE = `0.0`
- **Parity (INT8 vs PyTorch)**: Cosine Sim = `0.998058`, RMSE = `0.06232`

| Backend | Threads | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | < 20 ms p99 |
|---|---:|---:|---:|---:|---:|:---:|
| FP32 ONNX | 1 | 1.595 | 1.410 | 2.511 | 3.151 | PASS |
| FP32 ONNX | 4 | 0.907 | 0.635 | 1.440 | 5.024 | PASS |
| FP32 ONNX | 8 | 0.570 | 0.517 | 0.781 | 1.004 | PASS |
| INT8 ONNX | 1 | 1.911 | 1.720 | 2.940 | 3.395 | PASS |
| INT8 ONNX | 4 | 0.909 | 0.877 | 1.088 | 1.294 | PASS |
| INT8 ONNX | 8 | 0.918 | 0.860 | 1.316 | 1.603 | PASS |

## 2. Biometric Privacy Leakage vs. Motor-Imagery Utility (Unseen Test Runs 12, 14)

| Benchmark | Chance | Raw Baseline | PyTorch Sanitized | FP32 ONNX (Frozen) | INT8 ONNX (Frozen) | Adaptive / Retrained (30 ep) |
|---|---:|---:|---:|---:|---:|---:|
| `subject_id_all_to_mi` (109 subj) | 0.92% | **99.14%** | 0.73% | 0.71% | 0.65% | **8.51%** (median 5.00%) |
| `subject_id_mi_only` (109 subj) | 0.92% | **97.10%** | 0.92% | 0.92% | 0.92% | N/A |
| `mi_2class_run_disjoint` (L vs R) | 50.00% | **76.59%** | 66.22% | 66.22% | 66.16% | **73.48%** |
| `mi_4class_run_disjoint` (L/R/Fists/Feet) | 25.00% | **55.27%** | 36.49% | 36.49% | 36.37% | **41.52%** |
| `mi_2class_cross_subject` (11 subj) | 50.00% | **76.97%** | 69.09% | 69.09% | 69.70% | N/A |
| `mi_4class_cross_subject` (11 subj) | 25.00% | **53.53%** | 34.34% | 34.34% | 34.54% | N/A |

## 3. Welch PSD Spectral Bandpower Shift (Raw vs. Sanitized)

| Band | Raw Power | Sanitized Power | Change (dB) |
|---|---:|---:|---:|
| `delta_theta_1_7.5Hz` | 0.462739 | 0.656152 | +1.52 dB |
| `mu_7.5_13.5Hz` | 0.167803 | 0.000102 | -32.18 dB |
| `beta_13.5_31Hz` | 0.178981 | 0.008845 | -13.06 dB |
| `gamma_emg_31_50Hz` | 0.074546 | 0.000037 | -33.04 dB |
