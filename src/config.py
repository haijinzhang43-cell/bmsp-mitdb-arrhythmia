"""全局实验配置：MIT-BIH 心律失常心搏分类流水线。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "mitdb"
RESULTS_DIR = ROOT / "results"

# 采集参数（PhysioNet MIT-BIH Arrhythmia Database, 1.0.0）
FS = 360                    # 采样率 / Hz
ADC_GAIN = 200.0            # 单位 mV/ADC（头文件中的 gain / adc_gain）
BAND_LOW = 0.5              # 带通下截止 / Hz
BAND_HIGH = 40.0            # 带通上截止 / Hz
FILTER_ORDER = 3            # Butterworth 阶数（filtfilt 零相位）

# Pan-Tompkins 参数
MWI_WINDOW_S = 0.150        # 移动积分窗长（150 ms）
REFRACTORY_S = 0.200        # 不应期（200 ms）
SEARCH_BACK_S = 0.360       # 回溯搜峰窗口
DETECTION_TOLERANCE_S = 0.150  # AAMI 心搏匹配容差（±150 ms）

# 心搏切分窗口（相对 R 峰）
BEAT_PRE_S = 0.250          # R 峰前 250 ms（含 P 波）
BEAT_POST_S = 0.400         # R 峰后 400 ms（含 T 波）
BEAT_PRE = int(round(BEAT_PRE_S * FS))    # 90
BEAT_POST = int(round(BEAT_POST_S * FS))  # 144
BEAT_LEN = BEAT_PRE + BEAT_POST           # 234

# AAMI EC57 五类映射（N / S / V / F / Q）
AAMI_MAP = {}
for _sym in ("N", "L", "R", "B"):
    AAMI_MAP[_sym] = "N"
for _sym in ("A", "a", "J", "S"):
    AAMI_MAP[_sym] = "S"
for _sym in ("V", "E", "r"):
    AAMI_MAP[_sym] = "V"
AAMI_MAP["F"] = "F"
# 其余可分类心搏（含起搏、融合、未分类、逸搏等）归入 Q
OTHER_BEATS = set("/ f Q ? e j n p t u x X | v ~ @ ` '".split())
for _sym in OTHER_BEATS:
    AAMI_MAP[_sym] = "Q"

# 非心搏标注符号（节律/信号质量标记），不参与心搏统计
NON_BEAT_SYMBOLS = set("([)]!+^")
CLASS_LABELS = ["N", "S", "V", "F", "Q"]
CLASS_NAMES = {
    "N": "Normal / 正常及其束支传导阻滞",
    "S": "Supraventricular ectopic / 室上性异位",
    "V": "Ventricular ectopic / 室性异位",
    "F": "Fusion / 室性融合波",
    "Q": "Unknown / 其他与未分类",
}

# 按 AAMI EC57 建议剔除起搏记录（起搏脉冲显著改变 QRS 形态）
EXCLUDED_RECORDS = {102, 104, 107, 217}

# 记录级划分（避免同一记录跨集导致的数据泄漏）
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEED = 42

# 特征与建模
WELCH_NPERSEG = 128
HAAR_LEVELS = 3
ESTIMATORS = ("logreg", "rf", "hgb", "svm")
SVM_MAX_TRAIN = 20000
CV_FOLDS = 5
FIXED_POINT_BITS = (8, 10, 12, 14, 16)
