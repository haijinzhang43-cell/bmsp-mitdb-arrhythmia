"""分类模型、类别不平衡处理与评估指标。"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from . import config


def make_pipeline(name: str, seed: int = config.SEED) -> Pipeline:
    """构建 预处理(中位数填补 + 标准化) → 分类器 的流水线。"""
    if name == "logreg":
        clf = LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=seed
        )
    elif name == "rf":
        clf = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    elif name == "hgb":
        clf = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=seed,
        )
    elif name == "svm":
        clf = SVC(
            C=2.0, kernel="rbf", gamma="scale",
            class_weight="balanced", random_state=seed,
        )
    else:
        raise ValueError(f"未知模型：{name}")

    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", clf),
    ])


def _stratified_cap(X, y, cap: int, seed: int):
    """对 SVM 等复杂度较高的模型限制训练样本量（保持类别比例）。"""
    if X.shape[0] <= cap:
        return X, y
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        c_idx = np.flatnonzero(y == c)
        k = max(1, int(round(cap * c_idx.size / y.size)))
        idx.append(rng.choice(c_idx, size=min(k, c_idx.size), replace=False))
    sel = np.concatenate(idx)
    rng.shuffle(sel)
    return X[sel], y[sel]


def fit_model(name: str, X_train, y_train, seed: int = config.SEED):
    """训练分类器，返回已拟合流水线。"""
    pipe = make_pipeline(name, seed)
    X_fit, y_fit = X_train, y_train
    if name == "svm":
        X_fit, y_fit = _stratified_cap(X_train, y_train, config.SVM_MAX_TRAIN, seed)
    if name == "hgb":
        sw = compute_sample_weight("balanced", y_fit)
        pipe.fit(X_fit, y_fit, clf__sample_weight=sw)
    else:
        pipe.fit(X_fit, y_fit)
    return pipe


def evaluate_predictions(y_true, y_pred, labels=None) -> dict:
    """输出整体指标与逐类指标。"""
    labels = list(labels or config.CLASS_LABELS)
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    core4 = [c for c in labels if c in ("N", "S", "V", "F")]
    core3 = [c for c in labels if c in ("N", "S", "V")]
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    m4, m3 = np.isin(yt, core4), np.isin(yt, core3)
    core4_f1 = float(f1_score(yt[m4], yp[m4], labels=core4, average="macro", zero_division=0))
    core3_f1 = float(f1_score(yt[m3], yp[m3], labels=core3, average="macro", zero_division=0))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "core4_macro_f1": core4_f1,
        "core3_macro_f1": core3_f1,
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(s[i]),
            }
            for i, c in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, digits=4, zero_division=0
        ),
    }


def ablation_unweighted_rf(X_train, y_train, X_test, y_test, seed: int = config.SEED):
    """消融实验：去掉类别权重后的随机森林，用于展示不平衡处理效果。"""
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, max_features="sqrt",
            n_jobs=-1, random_state=seed,
        )),
    ])
    pipe.fit(X_train, y_train)
    return evaluate_predictions(y_test, pipe.predict(X_test))
