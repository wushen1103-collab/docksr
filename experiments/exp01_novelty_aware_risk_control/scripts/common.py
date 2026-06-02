from __future__ import annotations

import io
import json
import logging
import math
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

try:
    from scipy.stats import beta as scipy_beta
except Exception:  # pragma: no cover
    scipy_beta = None


SCRIPT_PATH = Path(__file__).resolve()
EXP_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[3]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_config(path: Path | str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_dir(path: Path | str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def setup_logger(name: str, log_path: Path | str) -> logging.Logger:
    log_path = Path(log_path)
    ensure_dir(log_path.parent)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def as_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def read_handoff_table(tar_path: Path | str, member: str) -> pd.DataFrame:
    tar_path = Path(tar_path)
    with tarfile.open(tar_path, "r:gz") as archive:
        handle = archive.extractfile(member)
        if handle is None:
            raise FileNotFoundError(f"missing_tar_member:{member}")
        payload = handle.read()
    buffer = io.BytesIO(payload)
    if member.endswith(".csv"):
        return pd.read_csv(buffer)
    if member.endswith(".parquet"):
        return pd.read_parquet(buffer)
    raise ValueError(f"unsupported_member_type:{member}")


def handoff_member_map() -> Dict[str, str]:
    prefix = "handoff_pose_mainline/artifacts"
    return {
        "eval_inputs_index": f"{prefix}/eval_inputs/eval_inputs_index.csv",
        "eval_sanity_report": f"{prefix}/eval_inputs/eval_sanity_report.csv",
        "pred_index_diffdock": f"{prefix}/final/pred_index_diffdock_final.csv",
        "pred_index_unimolv2": f"{prefix}/final/pred_index_unimolv2_final.csv",
        "pred_index_vina": f"{prefix}/final/pred_index_vina_final.csv",
        "raw_eval_diffdock": f"{prefix}/final/raw_eval_diffdock_final.parquet",
        "raw_eval_unimolv2": f"{prefix}/final/raw_eval_unimolv2_final.parquet",
        "raw_eval_vina": f"{prefix}/final/raw_eval_vina_final.parquet",
        "run_failures_diffdock": f"{prefix}/final/run_failures_diffdock_final.csv",
        "run_failures_unimolv2": f"{prefix}/final/run_failures_unimolv2_final.csv",
        "run_failures_vina": f"{prefix}/final/run_failures_vina_final.csv",
        "table_raw_metrics_final": f"{prefix}/final/table_raw_metrics_final.csv",
    }


def git_commit_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
    except Exception:
        return "UNKNOWN"


def write_json(path: Path | str, payload: Dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def write_text(path: Path | str, text: str) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def clopper_pearson_upper(failures: int, n: int, confidence: float = 0.95) -> float:
    if n <= 0:
        return float("nan")
    if failures <= 0:
        if scipy_beta is None:
            return 1.0 - (1.0 - confidence) ** (1.0 / n)
        return float(scipy_beta.ppf(confidence, 1, n))
    if failures >= n:
        return 1.0
    if scipy_beta is None:
        p = failures / n
        z = 1.959963984540054
        denom = 1.0 + (z * z / n)
        center = p + (z * z / (2.0 * n))
        radius = z * math.sqrt((p * (1 - p) / n) + (z * z / (4.0 * n * n)))
        return min(1.0, (center + radius) / denom)
    return float(scipy_beta.ppf(confidence, failures + 1, n - failures))


def infer_score_direction(scores: pd.Series, labels: pd.Series) -> str:
    mask = scores.notna() & labels.notna()
    if int(mask.sum()) < 8 or labels.loc[mask].nunique() < 2:
        return "higher_better"
    auc = roc_auc_score(labels.loc[mask].astype(int), scores.loc[mask].astype(float))
    return "higher_better" if auc >= 0.5 else "lower_better"


def align_score(scores: pd.Series, direction: str) -> pd.Series:
    numeric = as_numeric(scores)
    if direction == "lower_better":
        return -numeric
    return numeric


def compute_bin_edges(values: pd.Series, n_bins: int) -> List[float]:
    clean = as_numeric(values).dropna().astype(float)
    if clean.empty:
        raise ValueError("empty_bin_source")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(clean.to_numpy(), quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        raise ValueError("non_unique_bin_edges")
    return [float(x) for x in edges]


def assign_bins(values: pd.Series, edges: Sequence[float], missing_label: str) -> pd.Series:
    labels = [f"B{i}" for i in range(1, len(edges))]
    bins = pd.cut(
        as_numeric(values),
        bins=list(edges),
        labels=labels,
        include_lowest=True,
        duplicates="drop",
    ).astype("object")
    return bins.where(values.notna(), missing_label)


def compute_selective_metrics(success: pd.Series, accepted_mask: pd.Series) -> Dict[str, float]:
    success = as_numeric(success)
    accepted_mask = accepted_mask.fillna(False).astype(bool)
    n_total = int(len(success))
    n_accepted = int(accepted_mask.sum())
    n_rejected = int(n_total - n_accepted)

    accepted_success = float("nan")
    accepted_risk = float("nan")
    accepted_risk_cp95_upper = float("nan")
    rejected_success = float("nan")

    if n_accepted > 0:
        acc_success = success.loc[accepted_mask].dropna().astype(float)
        if not acc_success.empty:
            accepted_success = float(acc_success.mean())
            accepted_risk = float(1.0 - accepted_success)
            failures = int((1 - acc_success).sum())
            accepted_risk_cp95_upper = clopper_pearson_upper(failures=failures, n=len(acc_success))

    if n_rejected > 0:
        rej_success = success.loc[~accepted_mask].dropna().astype(float)
        if not rej_success.empty:
            rejected_success = float(rej_success.mean())

    return {
        "N": n_total,
        "coverage": float(n_accepted / n_total) if n_total > 0 else float("nan"),
        "accepted_success": accepted_success,
        "accepted_risk": accepted_risk,
        "accepted_risk_cp95_upper": accepted_risk_cp95_upper,
        "rejected_success": rejected_success,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
    }


def select_global_threshold(scores: pd.Series, labels: pd.Series, alpha: float) -> Dict[str, float]:
    scores = as_numeric(scores)
    labels = as_numeric(labels)
    valid = scores.notna() & labels.notna()
    if int(valid.sum()) == 0:
        return {
            "threshold": float("inf"),
            "n_calibration_rows": 0,
            "coverage": 0.0,
            "accepted_risk": float("nan"),
            "accepted_success": float("nan"),
            "fallback_reason": "no_valid_calibration_scores",
        }

    candidate_scores = np.sort(scores.loc[valid].astype(float).unique())[::-1]
    best = {
        "threshold": float(candidate_scores.max()) + 1e-12,
        "n_calibration_rows": int(valid.sum()),
        "coverage": 0.0,
        "accepted_risk": float("nan"),
        "accepted_success": float("nan"),
        "fallback_reason": "accept_none",
    }

    for threshold in candidate_scores:
        accepted = scores.loc[valid] >= threshold
        if int(accepted.sum()) == 0:
            continue
        accepted_success = float(labels.loc[valid].loc[accepted].mean())
        accepted_risk = float(1.0 - accepted_success)
        coverage = float(accepted.mean())
        if accepted_risk <= alpha + 1e-12 and coverage > best["coverage"] + 1e-12:
            best = {
                "threshold": float(threshold),
                "n_calibration_rows": int(valid.sum()),
                "coverage": coverage,
                "accepted_risk": accepted_risk,
                "accepted_success": accepted_success,
                "fallback_reason": "",
            }

    return best


def fit_oof_logistic(
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int,
    random_state: int,
    max_iter: int,
    class_weight: str | None,
) -> Tuple[pd.Series, LogisticRegression]:
    y = y.astype(int)
    if X.isna().any().any():
        raise ValueError("feature_matrix_contains_nan")
    if y.nunique() < 2:
        raise ValueError("single_class_calibration_label")

    n_splits = min(int(cv_folds), int(y.value_counts().min()))
    if n_splits < 2:
        raise ValueError("insufficient_cv_folds")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = pd.Series(np.nan, index=X.index, dtype=float)

    for train_idx, valid_idx in skf.split(X, y):
        model = LogisticRegression(
            max_iter=max_iter,
            class_weight=class_weight,
            solver="lbfgs",
            random_state=random_state,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof.iloc[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]

    fitted_model = LogisticRegression(
        max_iter=max_iter,
        class_weight=class_weight,
        solver="lbfgs",
        random_state=random_state,
    )
    fitted_model.fit(X, y)
    return oof, fitted_model


def list_output_files(output_dir: Path) -> List[str]:
    files: List[str] = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            files.append(str(path))
    return files


@dataclass
class MissingInputEvent:
    category: str
    detail: str

    def to_line(self) -> str:
        return f"{self.category}: {self.detail}"
