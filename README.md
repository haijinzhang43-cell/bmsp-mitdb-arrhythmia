# 基于 MIT-BIH 数据库的心律失常心搏分类：从信号处理流水线到嵌入式定点化评估

> 生物医学信号处理课程项目（BMSP Project） · 华侨大学 · 集成电路设计与集成系统专业 · 本科四年级
> 独立完成 · 可复现代码 · MIT-BIH Arrhythmia Database (PhysioNet 1.0.0)

## 1. 研究问题

**在公开双导联动态心电数据集上，一条完全由经典数字信号处理构成的低复杂度流水线（零相位带通滤波 + Pan-Tompkins R 峰检测 + 心搏切分 + 形态学/RR-HRV/频域/Haar 特征 + 类别加权分类器），能否在严重类别不平衡条件下实现对 AAMI EC57 五类心搏的可靠分类？其特征字长能否满足资源受限嵌入式/ASIC 前端的定点化部署要求？**

对应课程要求的三个层次：

| 层次 | 本项目的回答 |
| --- | --- |
| 采集方式理解 | 说明 MIT-BIH 的 360 Hz 双导联模拟磁带采集、11 bit ADC、导联选择与专家标注规范 |
| 信号处理流水线 | 预处理 → R 峰检测 → 心搏切分 → 52 维特征提取 → 分类/分析，全部从零实现并逐段定量验证 |
| 可复现与工程性 | 一键下载数据、固定随机种子、记录级划分、自动输出指标 JSON/CSV/图表，附完整实验报告 |

## 2. 数据集与采集方式

- **数据源**：[MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/)
- **采集**：48 条 30 分钟双导联动态心电图，来自 47 位受试者；原始模拟信号经带限（0.1–100 Hz）后以 **360 Hz**、**11 bit**（增益 200 ADC/mV，±5 mV 量程）数字化，约 650,000 点/导联/记录。
- **导联选择**：按 `MLII → V5 → V2 → V1 → I → II` 优先级选取每条记录的主节律导联（实际 44 条有效记录全部为 MLII）。
- **标注**：由心脏病专家逐搏标注（`.atr`），本实验按 **AAMI EC57** 合并为五类：

| 类别 | 含义 | 原始符号 |
| --- | --- | --- |
| `N` | 正常及束支传导阻滞 | N, L, R, B |
| `S` | 室上性异位搏动 | A, a, J, S |
| `V` | 室性异位搏动 | V, E, r |
| `F` | 室性融合波 | F |
| `Q` | 其他/未分类（起搏、逸搏、伪差等） | /, f, Q, ?, e, j, n, p, t, u, x, X, \|, v, ~, @, \`, ' |

- **剔除规则**：按 AAMI 建议排除 4 条含起搏脉冲的记录（102、104、107、217），保留 44 条记录；记录级划分避免同一记录跨训练/测试造成数据泄漏。

## 3. 信号处理流水线

```text
MIT-BIH .dat/.hea/.atr (360 Hz)
   │  导联选择 + 专家标注映射 (AAMI EC57)
   ▼
[预处理] 3 阶 Butterworth 0.5–40 Hz 零相位带通 (sosfiltfilt)
   │  抑制基线漂移 (<0.5 Hz) 与肌电/工频高频噪声 (>40 Hz)
   ▼
[R 峰检测] Pan-Tompkins (1985)，从零实现
   │  5 点微分 → 平方 → 150 ms 移动积分 → 自适应双阈值
   │  + 200 ms 不应期 + T 波判别 + 基于近期 RR 的回溯搜峰
   │  按 AAMI ±150 ms 容差与专家心搏一对一匹配，输出 SE / PP / F1
   ▼
[心搏切分] 以检测 R 峰为中心 [-0.25 s, +0.40 s] → 234 点窗口
   ▼
[特征提取] 52 维可解释特征
   ├─ 形态学 25 维：R 幅值、峰峰值、QRS 能量/占比、Q/S/T/P 波幅、QRS 宽度、斜率、偏度峰度…
   ├─ RR / HRV 12 维：前后 RR、局部均值/标准差、RR 比值、早搏提前率、瞬时心率、RMSSD5
   ├─ 频域 10 维：Welch PSD 的 VLF/LF/HF 功率、总功率、谱质心、主频、谱熵
   └─ Haar 小波 4 维：3 层正交 Haar 细节/近似能量占比（仅需加减与移位）
   ▼
[分类] 中位数填补 + 标准化 → 4 类分类器对比（共 52 维特征）
   │  Logistic Regression / Random Forest / HistGradientBoosting / RBF-SVM
   │  类别不平衡：class_weight='balanced'（或 balanced sample_weight）
   │  分层记录级 7 组划分（训练 32 / 验证 6 / 测试 6 条记录）；验证集选模，测试集一次评估；5 折记录级 CV
   ▼
[嵌入式评估] 标准化特征的有符号定点量化扫描 (8/10/12/14/16 bit)
```

### 为何这样设计

1. **零相位滤波**：`sosfiltfilt` 避免单向 IIR 带来的群延迟，保证 QRS 形态与 R 峰定位不被扭曲。
2. **Pan-Tompkins 而非直接调用现成 QRS 检测器**：实验要求理解经典算法；本项目实现完整自适应阈值、不应期、T 波抑制与回溯搜峰，并对低幅室性早搏做了近期 RR 自适应改进。
3. **分层记录级划分**：心搏之间高度相关，若随机切分心搏会造成严重数据泄漏、虚高准确率；按记录划分且用 `StratifiedGroupKFold` 平衡各折类别比例，更接近真实临床泛化能力。
4. **以 Macro-F1 为主指标**：`N` 类占 89.5%，仅报告 Accuracy 会掩盖少数类失效；同时报告核心四类（N/S/V/F）、核心三类（N/S/V）Macro-F1、每类 Precision/Recall/F1 与行归一化混淆矩阵。
5. **硬件视角**：52 维特征全部有明确物理意义，滤波、微分、积分、Welch/Haar 与树模型推理均可映射到低功耗 DSP / FPGA / ASIC；定点化扫描量化了字长与分类精度的权衡。

## 4. 目录结构

```text
.
├── README.md                 # 本文件
├── docs/实验报告.md           # 完整课程实验报告（中文）
├── download_data.py          # PhysioNet 数据下载器（多线程、断点续跑）
├── run_experiment.py         # 一键复现实验主程序
├── requirements.txt
├── src/
│   ├── config.py             # 采样率、滤波、AAMI 映射、划分与模型超参
│   ├── data_io.py            # 记录读取、导联选择、标注映射
│   ├── preprocessing.py      # 零相位带通滤波器
│   ├── pan_tompkins.py       # Pan-Tompkins 检测与 ±150 ms 匹配评估
│   ├── segmentation.py       # 心搏切分与标签关联
│   ├── features.py           # 52 维特征提取
│   ├── models.py             # 4 类分类器、类别权重与指标
│   ├── evaluation.py         # 6 张图表输出
│   └── quantization.py       # 定点化敏感度分析
├── results/                  # 运行后自动生成：metrics.json、CSV、6 张 PNG
├── data/mitdb/               # 运行后自动下载（.gitignore 排除，约 100 MB）
└── LICENSE
```

## 5. 复现步骤

```bash
# 1) 安装依赖（Python 3.10+）
pip install -r requirements.txt

# 2) 下载 MIT-BIH 数据库（48 条记录，约 100 MB，仅首次需要）
python download_data.py

# 3) 运行完整实验（约 3–5 分钟，固定随机种子 42）
python run_experiment.py

# 可选：指定数据/结果目录与随机种子
python run_experiment.py --data-dir data/mitdb --results-dir results --seed 42
```

运行结束后，`results/` 中将生成：

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | 全部汇总指标（检测、分类、CV、定点化、划分清单） |
| `detection_per_record.csv` | 每条记录的 R 峰检测 SE / PP / F1 |
| `model_comparison.csv` | 4 个模型 + 无权重消融的对比表 |
| `per_class_report.csv` | 最优模型逐类 Precision / Recall / F1 / Support |
| `best_model_report.txt` | sklearn 完整分类报告 |
| `feature_importance.csv` | 52 维特征重要性排序 |
| `cv_results.csv` | 5 折记录级交叉验证结果 |
| `quantization.csv` | 8/10/12/14/16 bit 定点字长扫描结果 |
| `fig01`–`fig06` | 流水线中间信号、类别分布、模型对比、混淆矩阵、特征重要性、定点化曲线 |

## 6. 实验结果

> 以下数值由 `python run_experiment.py` 自动生成（seed=42），详见 `results/metrics.json` 与 `docs/实验报告.md`。

<!-- RESULTS_START -->
实验条件：44 条有效记录、99,999 条心搏、52 维特征、随机种子 42；记录级分层划分（训练 32 / 验证 6 / 测试 6 条）。

### R 峰检测（AAMI ±150 ms 容差）

| 指标 | 数值 |
| --- | --- |
| 专家标注心搏数 / 检测心搏数 | 101,630 / 101,644 |
| TP / FP / FN | 100,036 / 1,608 / 1,594 |
| 灵敏度 SE | **0.9843** |
| 正预测率 PP | **0.9842** |
| 检测 F1 | **0.9842** |

### 心搏分类（测试集，13,330 条心搏）

最优模型：验证集 Macro-F1 最高的 **HistGradientBoosting**（0.4038）。

| 模型 | Accuracy | Macro-F1 (5 类) | 核心 4 类 F1 | 核心 3 类 F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.8087 | 0.3456 | 0.4274 | 0.5711 |
| Random Forest | 0.9569 | 0.3613 | 0.4520 | 0.6035 |
| **HistGradientBoosting** | **0.9516** | **0.4511** | **0.5588** | **0.7280** |
| RBF-SVM | 0.9391 | 0.4185 | 0.5238 | 0.6965 |
| RF（无类别权重消融） | 0.9554 | 0.3560 | 0.4459 | 0.5950 |

| 类别 | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| N | 0.9848 | 0.9683 | 0.9765 | 12,410 |
| S | 0.2311 | 0.6859 | 0.3457 | 156 |
| V | 0.9363 | 0.7851 | 0.8541 | 712 |
| F | 0.0769 | 0.0435 | 0.0556 | 23 |
| Q | 0.0182 | 0.0345 | 0.0238 | 29 |

- 5 折记录级分层交叉验证 Macro-F1：**0.4320 ± 0.0429**。
- 定点化扫描：8–16 bit 小数位宽下 Macro-F1 稳定在 **0.4478–0.4527**，与浮点基线 0.4511 基本一致；**8 bit 定点已足够**，对 ASIC 前端极为友好。
- 关键结论：N 与 V 分类可靠（F1 > 0.85），S 类受 P 波形态与 RR 重叠影响，F/Q 类因样本极少且定义模糊而成为主要瓶颈；详见 `docs/实验报告.md` 的误差分析。
<!-- RESULTS_END -->

## 7. 集成电路与嵌入式部署讨论

作为集成电路设计与集成系统专业项目，额外评估了算法在硬件前端落地的可行性：

- **算力与存储**：0.65 s 心搏窗口共 234 点；3 阶 Butterworth 可用 6 个二阶节（或直接 II 型级联）实现，微分与移动积分仅为加法/移位；Haar 3 层分解共 224 次加减法；Welch PSD 可用 128 点 radix-2 FFT（约 448 次蝶形运算）实现。
- **特征接口**：52 维 float32 特征仅需 208 B/搏；采用 8 bit 定点压缩至约 52 B/搏（4× 节省），且实验证明精度几乎无损，适合片上 SRAM 缓存与低功耗流式推理。
- **模型映射**：随机森林/梯度提升树推理仅含阈值比较，无需乘法器阵列，阈值可预编译为定点比较器；分类延迟在 microcontroller 级即可满足实时（心率 < 200 bpm 时每搏间隔 > 300 ms）。
- **定点化验证**：见 `results/quantization.csv` 与 `fig06_fixed_point_sweep.png`，定量给出小数位宽与 Macro-F1 的折中曲线。

## 8. 学术诚信声明

本项目为本人独立完成的课程实验：算法实现、实验设计、数据处理、图表与报告均为本人编写；所引用的公开数据集、经典算法与标准在文末列明，未使用他人代码或生成式内容直接替代实现，未组队。

## 9. 参考文献

1. Moody GB, Mark RG. *The MIT-BIH Arrhythmia Database*. IEEE Engineering in Medicine and Biology Magazine, 2001, 20(3):45–50. PhysioNet: https://physionet.org/content/mitdb/1.0.0/
2. Pan J, Tompkins WJ. *A Real-Time QRS Detection Algorithm*. IEEE Trans. Biomedical Engineering, 1985, 32(3):230–236.
3. ANSI/AAMI EC57:1998, *Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms*.
4. Welch PD. *The Use of Fast Fourier Transform for the Estimation of Power Spectra*. IEEE Trans. Audio and Electroacoustics, 1967, 15(2):70–73.
5. Breiman L. *Random Forests*. Machine Learning, 2001, 45:5–32.

## License

MIT — 详见 [LICENSE](LICENSE)。
