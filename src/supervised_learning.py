"""Helpers for Notebook 04 (supervised data completion).

Everything that is fitted (category lists, imputers, encoders, scalers, group
rates) is fitted on training data only; the functions take the training frame
explicitly so that the notebook cannot accidentally fit on test data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

MISSING_TOKEN = "__missing__"


# ---------------------------------------------------------------------------
# Feature frames for the different model families
# ---------------------------------------------------------------------------

def as_object_categories(frame: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Categorical columns as plain Python objects with np.nan for missing values."""
    out = frame.copy()
    for column in categorical:
        values = out[column].astype(object)
        out[column] = values.where(pd.notna(values), np.nan)
    return out


def fit_category_levels(train: pd.DataFrame, categorical: list[str]) -> dict[str, list]:
    """Category levels observed in the training data (sorted for reproducibility)."""
    return {c: sorted(train[c].dropna().astype(str).unique()) for c in categorical}


def to_xgb_frame(frame: pd.DataFrame, categorical: list[str], levels: dict[str, list]) -> pd.DataFrame:
    """Pandas categoricals with the training levels; unseen test categories become missing."""
    out = frame.copy()
    for column in categorical:
        out[column] = pd.Categorical(out[column].astype(object).where(out[column].notna(), np.nan)
                                     .map(lambda v: v if pd.isna(v) else str(v)),
                                     categories=levels[column])
    return out


def onehot_preprocessor(categorical: list[str], numeric: list[str], min_frequency: int = 50) -> ColumnTransformer:
    """Missing category -> own level, one-hot; numeric -> median + missing indicator, standardised."""
    return ColumnTransformer([
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                     sparse_output=False, dtype=np.float32)),
        ]), categorical),
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), numeric),
    ], verbose_feature_names_out=False)


def ordinal_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    """Ordinal codes for Random Forest; missing categories keep NaN (native RF support)."""
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=np.nan, dtype=np.float32), categorical),
        ("num", "passthrough", numeric),
    ], verbose_feature_names_out=False)


# ---------------------------------------------------------------------------
# Baseline: smoothed group rates (what a statistician would do without ML)
# ---------------------------------------------------------------------------

class GroupRateBaseline:
    """Hierarchical, smoothed event rate by groups of categorical variables.

    p(level 1) is shrunk towards the overall training rate, p(level 1 x level 2 ...)
    towards its parent, with pseudo-count ``m``. Unknown cells back off to the parent.
    """

    def __init__(self, hierarchy: list[str], m: float = 50.0):
        self.hierarchy, self.m = list(hierarchy), float(m)

    @staticmethod
    def _key(frame: pd.DataFrame, cols: list[str]) -> pd.Series:
        key = frame[cols[0]].astype(object).where(frame[cols[0]].notna(), MISSING_TOKEN).astype(str)
        for column in cols[1:]:
            key = key + "|" + frame[column].astype(object).where(frame[column].notna(), MISSING_TOKEN).astype(str)
        return key

    def fit(self, frame: pd.DataFrame, y) -> "GroupRateBaseline":
        y = pd.Series(np.asarray(y, dtype=float), index=frame.index)
        self.prior_ = float(y.mean())
        self.tables_ = []
        parent = pd.Series(self.prior_, index=frame.index)
        for depth in range(1, len(self.hierarchy) + 1):
            cols = self.hierarchy[:depth]
            key = self._key(frame, cols)
            stats = pd.DataFrame({"y": y, "parent": parent, "key": key}).groupby("key").agg(
                k=("y", "sum"), n=("y", "size"), parent=("parent", "first"))
            stats["rate"] = (stats["k"] + self.m * stats["parent"]) / (stats["n"] + self.m)
            self.tables_.append((cols, stats["rate"]))
            parent = key.map(stats["rate"])
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        p = pd.Series(self.prior_, index=frame.index)
        for cols, rates in self.tables_:
            mapped = self._key(frame, cols).map(rates)
            p = mapped.fillna(p)
        p = p.to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


# ---------------------------------------------------------------------------
# Metrics, thresholds and uncertainty
# ---------------------------------------------------------------------------

def threshold_max_f1(y_true, score) -> float:
    """Decision threshold maximising F1 of the positive class."""
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def threshold_for_recall(y_true, score, target_recall: float) -> float:
    """Highest threshold whose recall of the positive class is at least ``target_recall``."""
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    ok = np.where(recall[:-1] >= target_recall)[0]
    return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])


def binary_metrics(y_true, score, threshold: float) -> dict:
    """Threshold-free and threshold-dependent metrics, with confusion-matrix counts."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, score) if len(np.unique(score)) > 1 else 0.5,
        "PR-AUC": average_precision_score(y_true, score),
        "Brier": brier_score_loss(y_true, np.clip(score, 0, 1)),
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "F1": f1_score(y_true, pred, zero_division=0),
        "balanced accuracy": balanced_accuracy_score(y_true, pred),
        "MCC": matthews_corrcoef(y_true, pred) if pred.any() and not pred.all() else 0.0,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def bootstrap_scores(y_true, scores: dict[str, np.ndarray], n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap of ROC-AUC and PR-AUC (same resamples for every model)."""
    y_true = np.asarray(y_true).astype(int)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        yb = y_true[idx]
        for name, s in scores.items():
            sb = np.asarray(s)[idx]
            rows.append({"boot": b, "model": name, "ROC-AUC": roc_auc_score(yb, sb),
                         "PR-AUC": average_precision_score(yb, sb)})
    return pd.DataFrame(rows)


def multiclass_metrics(y_true, y_pred, labels: list) -> dict:
    """Accuracy-type metrics for a multi-class completion task."""
    from sklearn.metrics import accuracy_score
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro F1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted F1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
    }


# ---------------------------------------------------------------------------
# Simulated data loss
# ---------------------------------------------------------------------------

def mask_cells(frame: pd.DataFrame, columns: list[str], rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """MCAR: every cell of ``columns`` is removed independently with probability ``rate``."""
    out = frame.copy()
    if rate <= 0:
        return out
    hit = rng.random((len(out), len(columns))) < rate
    for j, column in enumerate(columns):
        out.loc[hit[:, j], column] = np.nan
    return out


def mask_block(frame: pd.DataFrame, columns: list[str], rate: float, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """Block loss: for a fraction ``rate`` of records, all ``columns`` are removed together."""
    out = frame.copy()
    rows = rng.random(len(out)) < rate
    if rows.any():
        out.loc[rows, columns] = np.nan
    return out, rows


def restore_categories(masked: pd.DataFrame, reference: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Re-apply the categorical dtype of ``reference`` after masking (NaN assignment can upcast)."""
    out = masked.copy()
    for column in categorical:
        if isinstance(reference[column].dtype, pd.CategoricalDtype):
            out[column] = pd.Categorical(out[column], categories=reference[column].cat.categories)
    return out


def fit_simple_imputer(train: pd.DataFrame, categorical: list[str], numeric: list[str]) -> dict:
    """Most frequent category / median value of each predictor in the training data."""
    fill = {c: train[c].mode(dropna=True).iloc[0] for c in categorical}
    fill.update({c: float(train[c].median()) for c in numeric})
    return fill


def apply_simple_imputer(frame: pd.DataFrame, fill: dict, categorical: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column, value in fill.items():
        if column in categorical and isinstance(out[column].dtype, pd.CategoricalDtype):
            out[column] = out[column].fillna(value)
        else:
            out[column] = out[column].fillna(value)
    return out


# ---------------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------------

def grouped_permutation_importance(predict, frame: pd.DataFrame, y_true, groups: dict[str, list[str]],
                                   n_repeats: int = 3, seed: int = 0) -> pd.DataFrame:
    """Drop in ROC-AUC / PR-AUC when all columns of a group are permuted together (rows shuffled jointly)."""
    y_true = np.asarray(y_true).astype(int)
    base = predict(frame)
    base_roc, base_pr = roc_auc_score(y_true, base), average_precision_score(y_true, base)
    rng = np.random.default_rng(seed)
    rows = []
    for name, columns in groups.items():
        for r in range(n_repeats):
            perm = rng.permutation(len(frame))
            shuffled = frame.copy()
            for column in columns:
                values = frame[column].to_numpy()[perm]
                if isinstance(frame[column].dtype, pd.CategoricalDtype):
                    shuffled[column] = pd.Categorical(values, categories=frame[column].cat.categories)
                else:
                    shuffled[column] = values
            s = predict(shuffled)
            rows.append({"group": name, "repeat": r,
                         "ROC-AUC drop": base_roc - roc_auc_score(y_true, s),
                         "PR-AUC drop": base_pr - average_precision_score(y_true, s)})
    return pd.DataFrame(rows)
