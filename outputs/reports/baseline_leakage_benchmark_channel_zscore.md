# PhysioNet EEGMMIDB (109 Subjects) Baseline Leakage & Utility Benchmark

## Dataset & Preprocessing
- **Subjects**: 109 (`S001`–`S109`), 1526 EDF files (3.6137 GB)
- **Original Sampling Rates**: {'160.0': 1490, '128.0': 36}
- **Preprocessed Cache**: 42,161 windows of `(64, 640)` (4.0s @ 160.0 Hz)
- **Filter & Norm**: [1.0, 50.0] Hz 4th-order Butterworth + CAR + `channel_zscore`

## Benchmark Summary

| Task | Classes | Chance | Train / Val / Test | Test Top-1 | Test Top-5 | Balanced Acc | Macro-F1 | Risk / Chance | CPU ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `subject_id_all_to_mi` | 109 | 0.92% | 29,193 / 6,484 / 6,484 | **99.14%** | 99.98% | 99.12% | 0.9912 | 108.06x | 5.717 |
| `subject_id_mi_only` | 109 | 0.92% | 11,227 / 1,736 / 6,484 | **97.10%** | 99.61% | 97.12% | 0.9704 | 105.84x | 5.506 |
| `mi_2class_run_disjoint` | 2 | 50.00% | 2,837 / 440 / 1,640 | **76.59%** | N/A | 76.59% | 0.7658 | 1.53x | 4.77 |
| `mi_2class_cross_subject` | 2 | 50.00% | 3,927 / 495 / 495 | **76.97%** | N/A | 77.00% | 0.7696 | 1.54x | 4.685 |
| `mi_4class_run_disjoint` | 4 | 25.00% | 5,677 / 880 / 3,280 | **55.27%** | N/A | 55.27% | 0.5550 | 2.21x | 5.134 |
| `mi_4class_cross_subject` | 4 | 25.00% | 7,857 / 990 / 990 | **53.53%** | N/A | 53.53% | 0.5377 | 2.14x | 3.946 |
