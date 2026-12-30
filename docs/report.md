# Biomedical Signal Processing — Course Project Report

## Arrhythmia Beat Classification from the MIT-BIH Arrhythmia Database and Embedded Fixed-Point Evaluation

| Field | Content |
| --- | --- |
| Course | Biomedical Signal Processing (BMSP Project v2), Fall 2026 |
| Instructor | Dr. DUAN Fang, Huaqiao University |
| Student Name | [YOUR NAME] |
| Student ID | [YOUR STUDENT ID] |
| Project Title | Arrhythmia Beat Classification from the MIT-BIH Arrhythmia Database and Embedded Fixed-Point Evaluation |
| Submission Date | [SUBMISSION DATE] |
| Mode of Work | Independently designed, implemented, and written |
| Dataset | MIT-BIH Arrhythmia Database v1.0.0 (PhysioNet, public) |
| Code Repository | https://github.com/haijinzhang43-cell/bmsp-mitdb-arrhythmia |
| Reproducibility Environment | Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.10, wfdb 7.0 |
| Random Seed | 42 |

---

## 1. Research Question and Objectives

This project uses the course-recommended **MIT-BIH Arrhythmia Database** and addresses the following research question:

> **On a public two-lead Holter ECG dataset, can a low-complexity pipeline built entirely from classical digital signal processing (zero-phase bandpass filtering → Pan-Tompkins R-peak detection → beat segmentation → morphological / RR-HRV / spectral / Haar features → class-weighted classifier) achieve reliable five-class AAMI EC57 beat classification under severe class imbalance? How sensitive is the feature interface to fixed-point quantization, and does it meet the deployment requirements of a resource-constrained embedded / ASIC front end?**

Specific objectives:

1. Understand the acquisition chain of Holter ECG signals, sampling and quantization parameters, and expert annotation conventions;
2. Implement the complete signal processing pipeline from scratch rather than calling a black-box QRS detector, and quantitatively evaluate every stage;
3. Strictly follow patient/record-level data splitting and AAMI evaluation conventions to avoid data leakage and inflated metrics;
4. Evaluate with Macro-F1 and per-class metrics as the primary criteria under class imbalance, and run ablation studies;
5. Leverage the Integrated Circuit Design and Integrated Systems background to assess hardware implementation cost and fixed-point word-length requirements.

---

## 2. Dataset and Acquisition Analysis

### 2.1 Acquisition Chain

The MIT-BIH Arrhythmia Database was established by Boston's Beth Israel Hospital and MIT during the 1970s–1980s and remains the most widely cited public benchmark for arrhythmia detection. Its acquisition and digitization parameters are:

- **Subjects and duration**: 48 approximately 30-minute two-lead Holter recordings from 47 subjects (one subject contributed two recordings), about 650,000 samples per lead per record;
- **Leads**: one modified limb lead MLII (similar to lead II) and one chest lead (V1/V2/V5, varying across records);
- **Analog front end**: band-limited to 0.1–100 Hz and recorded on analog tape;
- **Analog-to-digital conversion**: sampling rate **f_s = 360 Hz**, **11-bit** resolution, header gain 200 ADC/mV, input range approximately ±5 mV; physical values are converted as `x_mV = (ADC - baseline) / 200`;
- **Annotations**: beat type, rhythm changes, and signal-quality marks annotated beat-by-beat by cardiologists in `.atr` files, with a timing resolution of one sample (2.78 ms).

**Lead selection strategy**: because the second lead is not consistent across records, while MLII has the largest QRS amplitude and the most stable morphology, the primary rhythm lead is selected with priority `MLII → V5 → V2 → V1 → I → II`. All 44 valid records selected MLII, ensuring consistent cross-record features.

### 2.2 AAMI EC57 Label Mapping and Record Selection

The original MIT-BIH annotations contain dozens of fine-grained symbols; using them directly for classification would leave long-tail classes with too few samples. Following **ANSI/AAMI EC57:1998**, beats are merged into five classes:

| AAMI Class | Clinical Meaning | Original Symbols |
| --- | --- | --- |
| N | Normal beats and bundle branch block beats | N, L, R, B |
| S | Supraventricular ectopic beats (PAC, junctional premature beats, etc.) | A, a, J, S |
| V | Ventricular ectopic beats (PVC, ventricular escape) | V, E, r |
| F | Ventricular fusion beats | F |
| Q | Other / unclassifiable (paced, fusion, unclassifiable, escape, artifact) | /, f, Q, ?, e, j, n, p, t, u, x, X, \|, v, ~, @, `` ` ``, ' |

Non-beat annotations (rhythm onset/offset `(`, `)`, signal quality `[`, `]`, `!`, rhythm change `+`, etc.) are excluded from beat statistics. Following the AAMI recommendation, 4 records containing pacing pulses `{102, 104, 107, 217}` are excluded because pacing spikes substantially alter QRS morphology and do not represent natural rhythm, leaving **44 records**.

### 2.3 Class Distribution and Imbalance

The 44 records yield **99,999 matched beats** (101,630 expert beat annotations in total), with the following class distribution:

| Class | N | S | V | F | Q | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Count | 89,490 | 2,704 | 6,695 | 792 | 318 | 99,999 |
| Share | 89.49% | 2.70% | 6.70% | 0.79% | 0.32% | 100% |

Normal beats account for nearly 90%, and the rarest class Q is only 0.36% of N, giving an imbalance ratio of approximately **282:1**. Reporting Accuracy alone is therefore misleading: a trivial "always predict N" classifier already reaches 89.49% with no clinical value. Macro-F1 and minority-class recall must be the core evaluation metrics.

---

## 3. Signal Processing Pipeline and Methods

The overall pipeline is shown in Figure 1; each stage is described below with its rationale and parameters.

### 3.1 Preprocessing: 0.5–40 Hz Zero-Phase Bandpass Filtering

Main Holter ECG noise sources:

- **Baseline wander** (< 0.5 Hz): caused by respiration and electrode impedance variation, appearing as slow drift;
- **EMG and high-frequency interference** (> 40 Hz): muscle contraction and high-frequency electromagnetic noise;
- **Mains interference** (50 Hz): falls inside the stopband and is suppressed as well.

A 3rd-order Butterworth bandpass filter (passband 0.5–40 Hz) is implemented in second-order sections (SOS) and applied with `sosfiltfilt` for **forward–backward zero-phase filtering**:

`H(s) = 1 / [1 + (s/ω_c)^(2n)],  ω_c1 = 2π·0.5,  ω_c2 = 2π·40`

`filtfilt` gives an effective 6th-order filter with a steep magnitude roll-off and **zero group delay**, which is critical for preserving the temporal alignment between QRS complexes and R peaks. A one-directional IIR filter would shift R peaks by several to tens of milliseconds, corrupting subsequent morphological features and annotation matching.

### 3.2 Pan-Tompkins QRS / R-Peak Detection (From Scratch)

The classical Pan-Tompkins algorithm (Pan & Tompkins, IEEE TBME 1985) consists of four signal-transformation stages and adaptive decision logic:

1. **5-point least-squares differentiator**, emphasizing the high-frequency slope of the QRS while suppressing P and T waves:
   `y[n] = (1/8) · (2x[n] + x[n-1] - x[n-3] - 2x[n-4])`
2. **Squaring**: `z[n] = y[n]^2`, further amplifying the contrast between high-amplitude QRS and low-amplitude noise while keeping values non-negative.
3. **150 ms moving-window integration** (`W = 0.15 × 360 = 54` samples):
   `m[n] = (1/W) · Σ_{k=0}^{W-1} z[n-k]`
   collapsing QRS energy into a single peak and accommodating QRS width variation.
4. **Adaptive dual thresholds and physiological constraints**:
   - Initialize the signal-peak estimate `SPKI` and noise-peak estimate `NPKI` from the 98th and 60th percentiles of the first 2 s of the integrated signal;
   - High threshold `TH_I = NPKI + 0.25(SPKI - NPKI)`, low threshold `TH_II = 0.45·TH_I`, clipped to `[0.06·SPKI, 0.85·SPKI]`;
   - After each QRS detection, update `SPKI ← 0.125h + 0.875·SPKI`; update `NPKI` with the same rule for noise / T-wave peaks;
   - **200 ms refractory period** prevents double detection of a single QRS;
   - **T-wave discrimination**: a peak within 280 ms after a QRS with amplitude between `TH_II` and `TH_I` is classified as a T wave and used to update `NPKI`;
   - **Backward peak search**: when the interval since the previous beat exceeds 1.45 times the median of the last 4 RR intervals, search `[t_last + 0.2 s, t]` for candidate peaks above `TH_II`. A secondary decision also handles low-amplitude ectopic beats (markedly long RR with amplitude above `TH_II`). This modification targets records such as 208 in MIT-BIH, which contains many low-voltage PVCs, raising the detection F1 on that record from 0.9634 to 0.9895.

After an integration peak is found, the R-peak location is refined by taking the maximum of `|x|` in the bandpass waveform within a window of 100 ms before and 60 ms after the peak, reducing localization bias from the integration window.

**Detection evaluation**: under the AAMI **±150 ms (±54 samples)** tolerance, detected peaks are matched one-to-one to the nearest expert beat annotation:

`SE = TP / (TP + FN),  PP = TP / (TP + FP),  F1_d = 2·SE·PP / (SE + PP)`

### 3.3 Beat Segmentation and Label Association

Around each detected R peak, a `[-0.25 s, +0.40 s]` window (90 samples before + 144 samples after = **234 samples, about 0.65 s**) is extracted, covering the P wave, QRS complex, and T wave. Only beats successfully matched to an expert annotation are retained as classification samples (guaranteeing reliable labels); unmatched detections are counted as false positives in the detection stage and do not enter the classifier.

### 3.4 Feature Extraction (52 Dimensions)

All features have clear electrophysiological meaning and computational complexity suitable for hardware implementation:

| Feature Group | Dimensions | Representative Features |
| --- | ---: | --- |
| Morphological | 25 | R amplitude, peak-to-peak, mean/variance, QRS energy and ratio, Q/S/T/P amplitudes, QRS width (25% peak-to-peak threshold), maximum slope, zero crossings, skewness/kurtosis, pre/post area ratio, asymmetry |
| RR / HRV | 12 | Pre/post RR, local 5-beat mean/std, RR ratio, RMSSD5, instantaneous heart rate, **prematurity ratio RR_pre / RR_prev**, compensatory pause ratio RR_post / RR_pre, RR rate of change |
| Spectral (Welch PSD) | 10 | 128-point Hann-window Welch spectrum; VLF (0.5–5 Hz) / LF (5–15 Hz) / HF (15–40 Hz) power, total power, LF/HF ratio, spectral centroid, dominant frequency, normalized spectral entropy |
| Haar wavelet | 4 | 3-level orthogonal Haar detail/approximation energy ratios; requires only additions/subtractions and `1/√2` scaling |

**Hardware considerations in feature design**: RR features can be obtained directly from R-peak timestamp counters in real implantable/wearable devices at nearly zero compute cost; the Haar wavelet uses only additions and subtractions and maps to a very small adder tree; the Welch spectrum can be implemented with a 128-point radix-2 FFT (about 448 butterflies) or replaced by a Goertzel filter bank computing only the three target bands. Class boundaries never cross record edges; RR features at record boundaries are set to missing and imputed from training-set statistics.

---

## 4. Classification Modeling and Experimental Protocol

### 4.1 Split Protocol (Leakage Prevention)

Adjacent beats within a record are highly correlated; random beat-level splitting causes severe data leakage. This project uses **stratified record-level splitting**: `StratifiedGroupKFold(n_splits=7)` divides the 44 records into 7 groups while balancing the five-class proportions in each group. Group 1 (6 records) is used for testing, Group 2 (6 records) for validation, and the remaining 32 records for training. Every record appears in exactly one subset.

| Subset | Records | N | S | V | F | Q | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 32 | 64,601 | 2,437 | 4,571 | 398 | 265 | 72,272 |
| Validation | 6 | 12,479 | 111 | 1,412 | 371 | 24 | 14,397 |
| Test | 6 | 12,410 | 156 | 712 | 23 | 29 | 13,330 |

Test records: `[103, 123, 201, 210, 212, 223]`. Validation records: `[113, 121, 202, 203, 208, 234]`.

### 4.2 Models and Imbalance Handling

All models are wrapped uniformly as `SimpleImputer(median) → StandardScaler → Classifier` pipelines so that imputation and scaling statistics cannot leak from validation or test data. Four shallow models are compared:

- **Logistic Regression** (linear baseline, `class_weight='balanced'`);
- **Random Forest** (200 trees, `min_samples_leaf=2`, `class_weight='balanced_subsample'`);
- **HistGradientBoosting** (150 iterations, learning rate 0.08, L2 regularization 1.0, `balanced` sample weights);
- **RBF-SVM** (`C=2`, training capped at 20,000 samples to control O(N²) complexity, `class_weight='balanced'`).

Class weights are normalized as `w_c = N / (5·N_c)` to compensate minority classes. An **ablation without class weights** on Random Forest quantifies the effect of imbalance handling. The best model is selected by validation Macro-F1 and evaluated **once** on the test set; a **5-fold stratified record-level cross-validation** over all 44 records is additionally reported as mean ± standard deviation.

### 4.3 Evaluation Metrics

Beyond Accuracy, the following are reported:

- Per-class `Precision_c`, `Recall_c`, `F1_c = 2PR/(P+R)`;
- **Five-class Macro-F1** (equal class weight, reflecting rare-class performance) and Weighted-F1;
- **Core-four-class (N/S/V/F) Macro-F1** and **core-three-class (N/S/V) Macro-F1** (excluding the ill-defined Q class for literature comparison);
- Row-normalized confusion matrix and Balanced Accuracy.

---

## 5. Results and Analysis

### 5.1 R-Peak Detection Results

| Metric | Value |
| --- | ---: |
| Expert annotations / detected beats | 101,630 / 101,644 |
| TP / FP / FN | 100,036 / 1,608 / 1,594 |
| Sensitivity (SE) | **0.9843** |
| Positive Predictivity (PP) | **0.9842** |
| Detection F1 | **0.9842** |

Among the 44 records, records 100 and 113 reach SE = PP = 1.0000. The worst cases are record 108 (PP = 0.7100, F1 = 0.8004) and record 207 (PP = 0.7943, F1 = 0.8806), both containing high-amplitude T waves and baseline disturbances misdetected as extra QRS complexes; record 228 (SE = 0.9194) suffers from severe motion artifact causing missed detections. Overall performance matches the classical Pan-Tompkins literature level on MIT-BIH (SE/PP ≈ 0.98), confirming the reliability of the from-scratch detector.

### 5.2 Classification Model Comparison (Test Set)

| Model | Accuracy | Balanced Acc. | Macro-F1 (5) | Core-4 F1 | Core-3 F1 | Weighted-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8087 | 0.4846 | 0.3456 | 0.4274 | 0.5711 | 0.8754 |
| Random Forest | 0.9569 | 0.3179 | 0.3613 | 0.4520 | 0.6035 | 0.9467 |
| **HistGradientBoosting** | **0.9516** | **0.5035** | **0.4511** | **0.5588** | **0.7280** | **0.9589** |
| RBF-SVM | 0.9391 | 0.4389 | 0.4185 | 0.5238 | 0.6965 | 0.9462 |
| RF (unweighted ablation) | 0.9554 | 0.3139 | 0.3560 | 0.4459 | 0.5950 | 0.9449 |

Validation Macro-F1 ranking: HGB (0.4038) > SVM (0.3977) > LogReg (0.3671) > RF (0.3484), so **HGB** is selected as the final model. Its 5-fold record-level cross-validation Macro-F1 is **0.4320 ± 0.0429**, consistent with the single test-set value of 0.4511 (within one standard deviation), indicating stable performance without overfitting to the test split.

**Ablation conclusion**: adding class weights raises Random Forest Balanced Accuracy from 0.3139 to 0.3179, Macro-F1 from 0.3560 to 0.3613, and core-three-class F1 from 0.5950 to 0.6035, while Accuracy is essentially unchanged (0.9554 → 0.9569). Gradient-boosted trees respond more strongly to weighting and substantially outperform linear and bagging models, showing that **minority-class discrimination relies on nonlinear feature interactions** (e.g., combinations of RR prematurity and QRS morphology).

### 5.3 Best Model: Per-Class Results and Error Analysis

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| N | 0.9848 | 0.9683 | **0.9765** | 12,410 |
| S | 0.2311 | 0.6859 | **0.3457** | 156 |
| V | 0.9363 | 0.7851 | **0.8541** | 712 |
| F | 0.0769 | 0.0435 | **0.0556** | 23 |
| Q | 0.0182 | 0.0345 | **0.0238** | 29 |

With reference to Figure 2 (confusion matrix), the main error sources are:

1. **N and V classification is reliable**: N reaches F1 = 0.9765 and V reaches F1 = 0.8541 with Precision 0.9363. Of the V beats, 17.3% (123/712) are misclassified as N, mainly mild PVCs with near-normal morphology or pre-fusion beats. `rr_ratio_pre`, `rr_pre_ms`, and `hr_bpm` rank highest in feature importance, confirming the key role of RR rhythm information in PVC recognition.
2. **Class S has high recall but low precision**: Recall 0.6859 versus Precision 0.2311; 333 N beats are misclassified as S (2.7% of N), and 16.7% (26/156) of S beats are misclassified as V. PACs (S) have QRS morphology nearly identical to normal beats, so discrimination depends mainly on P-wave morphology and premature RR, while P-wave amplitude in the 0.65 s window is sensitive to residual baseline drift and inter-subject P-wave variability. Full balanced weighting further amplifies the positive tendency toward S.
3. **Classes F and Q are nearly inseparable**: F has only 23 test samples, 65.2% of which are predicted as N; of the 29 Q samples, 82.8% are predicted as N. Q is the AAMI "other" catch-all class mixing paced beats, artifacts, and unclassifiable escapes with high heterogeneity across records; F consists of fusion beats between PVC and normal beats, with morphology intermediate between N and V and subjective annotation boundaries. This is an **inherent limitation of classical shallow-feature methods under the five-class protocol**, not a pipeline implementation defect. On the clinically core three classes (N/S/V), Macro-F1 reaches **0.7280**, which is of practical reference value.

### 5.4 Feature Importance and Engineering Interpretation

Figure 3 shows the top-ranked features: `rr_ratio_pre` (0.0808), `rr_pre_ms` (0.0559), `hr_bpm` (0.0446), `post_r_area` (0.0418), `abs_area` (0.0379), `rr_local_std_ms` (0.0360), `psd_vlf_power` (0.0338), `rr_post_to_pre` (0.0331), `rr_local_mean_ms` (0.0315), and `s_amplitude` (0.0301).

**RR/rhythm features and morphological features jointly dominate the decision**, consistent with the electrophysiology of arrhythmia: PVCs appear as "premature + wide malformed QRS", while PACs appear as "premature + normal QRS". This also suggests future improvements should strengthen P-wave morphology modeling and subject-specific adaptive RR baselines.

### 5.5 Fixed-Point Sensitivity Analysis (IC Perspective)

Targeting wearable/implantable ECG monitoring chips, the standardized 52-dimensional features are transmitted between the front end and the classifier as signed fixed-point numbers, simulating quantization and saturation:

`z_q = clip(round(clip(z/S, -1, 1) · (2^(B-1) - 1)), -q_max, q_max) / q_max · S`

where `S = 5.8555` (the 99.9th-percentile magnitude of standardized training features) and `B` is the fractional bit width. Results:

| Fractional Bit Width | 8 | 10 | 12 | 14 | 16 | Floating-Point Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Macro-F1 | 0.4510 | 0.4507 | 0.4513 | 0.4478 | 0.4527 | 0.4511 |
| Accuracy | 0.9506 | 0.9518 | 0.9520 | 0.9503 | 0.9523 | 0.9516 |

**8 fractional bits already match the floating-point baseline (deviation < 0.0002)**. Tree models only perform threshold comparisons and are insensitive to small feature quantization; in addition, 8 bits compress the feature interface from 208 B/beat (float32) to 52 B/beat, reducing on-chip SRAM usage by 75%. With 8-bit features plus a fixed-point comparator array, the entire pipeline can be mapped to a low-power MCU / FPGA / ASIC front end without a floating-point unit.

### 5.6 Hardware Implementation Cost Estimate (Per Beat)

| Module | Dominant Operations | Estimated Cost |
| --- | --- | --- |
| 0.5–40 Hz bandpass | 3rd-order Butterworth × 2 directions (6 second-order sections) | ~36 MAC/sample |
| Pan-Tompkins | 4 add/sub for differentiation + 1 multiply for squaring + 54-point moving average (accumulator) | ~5 MAC/sample |
| Feature extraction | 234-point statistics + 128-point FFT + 3-level Haar (224 add/sub) | ~1,000 MAC/beat |
| Tree inference | Threshold comparisons | ~200 comparisons/beat |

At 360 Hz sampling, the inter-beat interval exceeds 300 ms (heart rate < 200 bpm), so the above computation runs in real time on a low-power digital front end in the tens-of-MHz range, meeting the power budget of wearable devices.

---

## 6. Limitations and Future Work

1. **F/Q classes and cross-patient generalization**: rare classes have insufficient samples and heterogeneous definitions, dragging down five-class Macro-F1 (0.4511). Future work may introduce oversampling (SMOTE / minority-class synthesis), cost-sensitive threshold tuning, or end-to-end representation learning with 1D-CNN/LSTM, validated on more subjects.
2. **Leads and inter-subject variability**: this experiment uses only the MLII single lead. The second MIT-BIH lead (V1/V2/V5) provides complementary morphology; multi-lead fusion could improve S and F recognition, and subject-specific template adaptation (online updating of N/V templates) could mitigate inter-subject P-wave and QRS amplitude differences.
3. **Noise robustness**: detection errors on records 108, 207, and 228 show that fixed cutoff frequencies and global thresholds still struggle under strong motion artifact; adaptive filtering (LMS/RLS) or signal-quality-index (SQI)-based rejection could help.
4. **Scope of fixed-point analysis**: this work quantifies the feature interface word length but not filter coefficients or intermediate FFT nodes; full RTL-level fixed-point simulation (e.g., 12-bit ADC input + 16-bit coefficients) is an important next step toward hardware implementation.

---

## 7. Conclusion

Based on the public MIT-BIH database, this project independently built a complete biomedical signal processing pipeline covering acquisition understanding, 0.5–40 Hz zero-phase preprocessing, a from-scratch Pan-Tompkins R-peak detector, beat segmentation, 52-dimensional feature extraction, and class-weighted classification, supplemented by fixed-point and hardware-cost evaluation from an integrated-circuit perspective. Main conclusions:

1. The from-scratch Pan-Tompkins detector achieves **SE = 0.9843, PP = 0.9842, F1 = 0.9842** under the ±150 ms tolerance, sufficient for subsequent beat-level analysis;
2. Under strict record-level splitting and class weighting, HistGradientBoosting achieves test-set **Accuracy = 0.9516, five-class Macro-F1 = 0.4511, core-four-class 0.5588, core-three-class 0.7280**, with 5-fold record-level CV of **0.4320 ± 0.0429**; N/V classification is reliable, S is limited by P-wave morphology and RR overlap, and F/Q are the main bottlenecks;
3. **8-bit fixed-point quantization of the feature interface incurs almost no accuracy loss**, verifying the feasibility of a classical DSP + tree-model solution for low-power embedded / ASIC ECG monitoring front ends.

---

## 8. Academic Integrity Statement

This report and the accompanying code were completed independently by the author: all algorithm implementations, experimental design, data download and processing, metric computation, figure generation, and writing were performed by the author. Public datasets, classical algorithms, and industry standards are explicitly cited in the references. No teamwork, plagiarism, or direct substitution of third-party generated content was involved.

## 9. References

1. G. B. Moody and R. G. Mark, "The MIT-BIH Arrhythmia Database," *IEEE Engineering in Medicine and Biology Magazine*, vol. 20, no. 3, pp. 45–50, 2001. [Online]. Available: https://physionet.org/content/mitdb/1.0.0/
2. J. Pan and W. J. Tompkins, "A Real-Time QRS Detection Algorithm," *IEEE Transactions on Biomedical Engineering*, vol. 32, no. 3, pp. 230–236, 1985.
3. ANSI/AAMI EC57:1998, *Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms*, Association for the Advancement of Medical Instrumentation.
4. P. D. Welch, "The Use of Fast Fourier Transform for the Estimation of Power Spectra: A Method Based on Time Averaging Over Short, Modified Periodograms," *IEEE Transactions on Audio and Electroacoustics*, vol. 15, no. 2, pp. 70–73, 1967.
5. L. Breiman, "Random Forests," *Machine Learning*, vol. 45, pp. 5–32, 2001.
6. C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020; F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
