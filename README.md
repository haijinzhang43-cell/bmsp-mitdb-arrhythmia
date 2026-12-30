# Arrhythmia Beat Classification from the MIT-BIH Database: From Signal Processing Pipeline to Embedded Fixed-Point Evaluation

> Biomedical Signal Processing Course Project (BMSP Project v2) · Huaqiao University · Integrated Circuit Design and Integrated Systems · Senior Undergraduate
> Independently completed · Reproducible code · MIT-BIH Arrhythmia Database (PhysioNet 1.0.0)

## 1. Research Question

**On a public two-lead Holter ECG dataset, can a low-complexity pipeline built entirely from classical digital signal processing (zero-phase bandpass filtering + Pan-Tompkins R-peak detection + beat segmentation + morphological / RR-HRV / spectral / Haar features + class-weighted classifier) achieve reliable five-class AAMI EC57 beat classification under severe class imbalance? Can its feature word length satisfy the fixed-point deployment requirements of a resource-constrained embedded / ASIC front end?**

The project addresses the three levels required by the course:

| Level | How this project answers it |
| --- | --- |
| Acquisition understanding | Documents MIT-BIH 360 Hz two-lead analog tape acquisition, 11-bit ADC, lead selection, and expert annotation conventions |
| Signal processing pipeline | Preprocessing → R-peak detection → beat segmentation → 52-dimensional feature extraction → classification/analysis, all implemented from scratch and quantitatively validated stage by stage |
| Reproducibility and engineering | One-command data download, fixed random seed, record-level splitting, automatic JSON/CSV/figure outputs, and a full English project report |

## 2. Dataset and Acquisition

- **Source**: [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/)
- **Acquisition**: 48 thirty-minute two-lead Holter recordings from 47 subjects; analog signals band-limited to 0.1–100 Hz and digitized at **360 Hz**, **11 bits** (gain 200 ADC/mV, ±5 mV range), about 650,000 samples per lead per record.
- **Lead selection**: primary rhythm lead chosen by priority `MLII → V5 → V2 → V1 → I → II` (all 44 valid records selected MLII).
- **Annotations**: beat-by-beat expert annotations (`.atr`), merged into five classes under **AAMI EC57**:

| Class | Meaning | Original Symbols |
| --- | --- | --- |
| `N` | Normal and bundle branch block beats | N, L, R, B |
| `S` | Supraventricular ectopic beats | A, a, J, S |
| `V` | Ventricular ectopic beats | V, E, r |
| `F` | Ventricular fusion beats | F |
| `Q` | Other / unclassifiable (paced, escape, artifact, etc.) | /, f, Q, ?, e, j, n, p, t, u, x, X, \|, v, ~, @, \`, ' |

- **Exclusion rule**: 4 records containing pacing pulses (102, 104, 107, 217) are excluded per AAMI recommendation, leaving 44 records; record-level splitting prevents the same record from crossing train/test boundaries.

## 3. Signal Processing Pipeline

```text
MIT-BIH .dat/.hea/.atr (360 Hz)
   │  Lead selection + expert annotation mapping (AAMI EC57)
   ▼
[Preprocessing] 3rd-order Butterworth 0.5–40 Hz zero-phase bandpass (sosfiltfilt)
   │  Suppress baseline drift (<0.5 Hz) and EMG / mains high-frequency noise (>40 Hz)
   ▼
[R-Peak Detection] Pan-Tompkins (1985), implemented from scratch
   │  5-point differentiation → squaring → 150 ms moving integration → adaptive dual thresholds
   │  + 200 ms refractory period + T-wave discrimination + recent-RR backward peak search
   │  One-to-one matching with expert beats under AAMI ±150 ms tolerance: SE / PP / F1
   ▼
[Beat Segmentation] [-0.25 s, +0.40 s] around each detected R peak → 234-sample window
   ▼
[Feature Extraction] 52 interpretable features
   ├─ Morphological (25): R amplitude, peak-to-peak, QRS energy/ratio, Q/S/T/P amplitudes,
   │                     QRS width, slope, skewness/kurtosis, ...
   ├─ RR / HRV (12): pre/post RR, local mean/std, RR ratio, prematurity ratio,
   │                 instantaneous heart rate, RMSSD5
   ├─ Spectral (10): Welch PSD VLF/LF/HF power, total power, spectral centroid,
   │                 dominant frequency, spectral entropy
   └─ Haar wavelet (4): 3-level orthogonal detail/approximation energy ratios
                        (additions/subtractions and shifts only)
   ▼
[Classification] Median imputation + standardization → 4 classifier families (52 features)
   │  Logistic Regression / Random Forest / HistGradientBoosting / RBF-SVM
   │  Class imbalance: class_weight='balanced' (or balanced sample_weight)
   │  Stratified record-level 7-group split (32 train / 6 val / 6 test records);
   │  model selection on validation, single evaluation on test; 5-fold record-level CV
   ▼
[Embedded Evaluation] Signed fixed-point quantization sweep (8/10/12/14/16 bits)
```

### Design Rationale

1. **Zero-phase filtering**: `sosfiltfilt` avoids the group delay of one-directional IIR filtering, preserving QRS morphology and R-peak location.
2. **Pan-Tompkins from scratch rather than a ready-made QRS detector**: the assignment requires understanding a classical algorithm. This project implements full adaptive thresholds, refractory period, T-wave suppression, and backward peak search, with a recent-RR adaptation for low-amplitude PVCs.
3. **Stratified record-level splitting**: adjacent beats are strongly correlated; random beat-level splitting causes severe data leakage and inflated accuracy. Record-level splitting with `StratifiedGroupKFold` balances class ratios across folds and better reflects clinical generalization.
4. **Macro-F1 as the primary metric**: class `N` makes up 89.5%, so Accuracy alone hides minority-class failure. Core-four-class (N/S/V/F) and core-three-class (N/S/V) Macro-F1, per-class Precision/Recall/F1, and a row-normalized confusion matrix are also reported.
5. **Hardware perspective**: all 52 features have clear physical meaning; filtering, differentiation, integration, Welch/Haar transforms, and tree inference map cleanly onto low-power DSP / FPGA / ASIC. The fixed-point sweep quantifies the word-length versus accuracy trade-off.

## 4. Repository Structure

```text
.
├── README.md                 # This document (English code documentation)
├── README_CN.md              # Chinese version (reference)
├── docs/report.md            # Full English course project report
├── docs/BMSP_Project_Report.pdf       # Report PDF for submission
├── docs/BMSP_Code_Documentation.pdf   # Code documentation PDF for submission
├── download_data.py          # PhysioNet downloader (multi-threaded, resumable)
├── run_experiment.py         # One-command reproducible experiment
├── requirements.txt
├── src/
│   ├── config.py             # Sampling rate, filtering, AAMI mapping, split, hyperparameters
│   ├── data_io.py            # Record reading, lead selection, annotation mapping
│   ├── preprocessing.py      # Zero-phase bandpass filter
│   ├── pan_tompkins.py       # Pan-Tompkins detection and ±150 ms matching evaluation
│   ├── segmentation.py       # Beat segmentation and label association
│   ├── features.py           # 52-dimensional feature extraction
│   ├── models.py             # 4 classifiers, class weights, metrics
│   ├── evaluation.py         # 6 result figures
│   └── quantization.py       # Fixed-point sensitivity analysis
├── results/                  # Generated: metrics.json, CSVs, 6 PNG figures
├── data/mitdb/               # Downloaded automatically (.gitignore excluded, ~100 MB)
└── LICENSE
```

## 5. Reproduction Steps

```bash
# 1) Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2) Download MIT-BIH (48 records, ~100 MB, first run only)
python download_data.py

# 3) Run the full experiment (~3–5 min, fixed random seed 42)
python run_experiment.py

# Optional: custom data/results directories and seed
python run_experiment.py --data-dir data/mitdb --results-dir results --seed 42
```

Outputs in `results/`:

| File | Content |
| --- | --- |
| `metrics.json` | All aggregated metrics (detection, classification, CV, quantization, split manifest) |
| `detection_per_record.csv` | Per-record R-peak detection SE / PP / F1 |
| `model_comparison.csv` | 4 models + unweighted ablation comparison |
| `per_class_report.csv` | Best model per-class Precision / Recall / F1 / Support |
| `best_model_report.txt` | Full sklearn classification report |
| `feature_importance.csv` | Ranking of all 52 features |
| `cv_results.csv` | 5-fold record-level cross-validation results |
| `quantization.csv` | 8/10/12/14/16-bit fixed-point sweep |
| `fig01`–`fig06` | Pipeline signals, class distribution, model comparison, confusion matrix, feature importance, fixed-point curve |

## 6. Experimental Results

> The numbers below are generated automatically by `python run_experiment.py` (seed=42); see `results/metrics.json` and `docs/report.md` for full details.

<!-- RESULTS_START -->
Setup: 44 valid records, 99,999 beats, 52 features, random seed 42; stratified record-level split (32 train / 6 val / 6 test records).

### R-Peak Detection (AAMI ±150 ms tolerance)

| Metric | Value |
| --- | --- |
| Expert annotations / detected beats | 101,630 / 101,644 |
| TP / FP / FN | 100,036 / 1,608 / 1,594 |
| Sensitivity (SE) | **0.9843** |
| Positive Predictivity (PP) | **0.9842** |
| Detection F1 | **0.9842** |

### Beat Classification (Test Set, 13,330 beats)

Best model: **HistGradientBoosting**, selected by validation Macro-F1 (0.4038).

| Model | Accuracy | Macro-F1 (5) | Core-4 F1 | Core-3 F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.8087 | 0.3456 | 0.4274 | 0.5711 |
| Random Forest | 0.9569 | 0.3613 | 0.4520 | 0.6035 |
| **HistGradientBoosting** | **0.9516** | **0.4511** | **0.5588** | **0.7280** |
| RBF-SVM | 0.9391 | 0.4185 | 0.5238 | 0.6965 |
| RF (unweighted ablation) | 0.9554 | 0.3560 | 0.4459 | 0.5950 |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| N | 0.9848 | 0.9683 | 0.9765 | 12,410 |
| S | 0.2311 | 0.6859 | 0.3457 | 156 |
| V | 0.9363 | 0.7851 | 0.8541 | 712 |
| F | 0.0769 | 0.0435 | 0.0556 | 23 |
| Q | 0.0182 | 0.0345 | 0.0238 | 29 |

- 5-fold stratified record-level CV Macro-F1: **0.4320 ± 0.0429**.
- Fixed-point sweep: Macro-F1 remains stable at **0.4478–0.4527** for 8–16 fractional bits, matching the floating-point baseline of 0.4511; **8-bit fixed point is sufficient**, highly favorable for an ASIC front end.
- Key conclusion: N and V classification is reliable (F1 > 0.85), S is limited by P-wave morphology and RR overlap, and F/Q are the main bottlenecks due to very few samples and ambiguous definitions; see the error analysis in `docs/report.md`.
<!-- RESULTS_END -->

## 7. Integrated Circuit and Embedded Deployment Discussion

As an Integrated Circuit Design and Integrated Systems project, hardware feasibility of the algorithm is additionally evaluated:

- **Compute and storage**: the 0.65 s beat window has 234 samples; the 3rd-order Butterworth filter can be realized with 6 second-order sections (or direct-form II cascades), while differentiation and moving integration need only additions/shifts; 3-level Haar decomposition takes 224 additions/subtractions; Welch PSD can use a 128-point radix-2 FFT (about 448 butterflies).
- **Feature interface**: 52 float32 features require only 208 B/beat; 8-bit fixed-point compresses this to ~52 B/beat (4× reduction) with almost no accuracy loss, suitable for on-chip SRAM buffering and low-power streaming inference.
- **Model mapping**: Random Forest / gradient-boosted tree inference consists only of threshold comparisons, requiring no multiplier array; thresholds can be compiled into fixed-point comparators; inference latency on a microcontroller easily meets real-time constraints (inter-beat interval > 300 ms for heart rate < 200 bpm).
- **Fixed-point verification**: see `results/quantization.csv` and `fig06_fixed_point_sweep.png` for the quantitative fractional-bit-width versus Macro-F1 trade-off curve.

## 8. Academic Integrity Statement

This project is independently completed coursework: algorithm implementation, experimental design, data processing, figures, and report were written by the author. Public datasets, classical algorithms, and standards are cited in the references. No third-party code or generated content was used to replace the implementation, and no teamwork was involved.

## 9. References

1. Moody GB, Mark RG. *The MIT-BIH Arrhythmia Database*. IEEE Engineering in Medicine and Biology Magazine, 2001, 20(3):45–50. PhysioNet: https://physionet.org/content/mitdb/1.0.0/
2. Pan J, Tompkins WJ. *A Real-Time QRS Detection Algorithm*. IEEE Trans. Biomedical Engineering, 1985, 32(3):230–236.
3. ANSI/AAMI EC57:1998, *Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms*.
4. Welch PD. *The Use of Fast Fourier Transform for the Estimation of Power Spectra*. IEEE Trans. Audio and Electroacoustics, 1967, 15(2):70–73.
5. Breiman L. *Random Forests*. Machine Learning, 2001, 45:5–32.

## License

MIT — see [LICENSE](LICENSE).
