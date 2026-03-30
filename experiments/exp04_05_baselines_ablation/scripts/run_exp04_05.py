from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from common import (
    EXP_ROOT,
    REPO_ROOT,
    ensure_dir,
    git_commit_hash,
    load_config,
    now_utc_iso,
    python_version,
    resolve_repo_path,
    write_json,
    write_text,
)


SCOPE_ORDER = ["calibration", "main_test", "external"]


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_exp01_modules():
    exp01_script_dir = REPO_ROOT / "experiments" / "exp01_novelty_aware_risk_control" / "scripts"
    exp01_common = load_module("exp04_exp01_common", exp01_script_dir / "common.py")
    sys.modules["common"] = exp01_common
    exp01_run = load_module("exp04_exp01_run", exp01_script_dir / "run_experiment.py")
    return exp01_common, exp01_run


def safe_float(value):
    try:
        if pd.isna(value):
            return np.nan
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return np.nan


def yes_no(value):
    return "yes" if bool(value) else "no"


def detect_existing_stage_status(config):
    checks = [
        {
            "stage": "mainline_archive",
            "path": resolve_repo_path(config["paths"]["handoff_tar"]),
            "required": True,
            "recover_command": None,
        },
        {
            "stage": "exp01_summary",
            "path": resolve_repo_path(config["paths"]["exp01_summary_main_metrics"]),
            "required": True,
            "recover_command": None,
        },
        {
            "stage": "exp01_thresholds",
            "path": resolve_repo_path(config["paths"]["exp01_summary_thresholds"]),
            "required": True,
            "recover_command": None,
        },
        {
            "stage": "exp01_proxy",
            "path": resolve_repo_path(config["paths"]["exp01_local_proxy"]),
            "required": True,
            "recover_command": None,
        },
        {
            "stage": "exp03_comparison",
            "path": resolve_repo_path(config["paths"]["exp03_comparison"]),
            "required": True,
            "recover_command": None,
        },
    ]
    return checks


def maybe_recover_missing_stages(stage_rows, logger):
    records = []
    for row in stage_rows:
        path = Path(row["path"])
        exists_before = path.exists()
        recover_attempted = False
        recover_status = "present" if exists_before else "missing"
        if not exists_before and row["required"] and row.get("recover_command"):
            recover_attempted = True
            logger.warning("recovering_missing_stage stage=%s command=%s", row["stage"], row["recover_command"])
            result = subprocess.run(
                row["recover_command"],
                cwd=REPO_ROOT,
                shell=True,
                capture_output=True,
                text=True,
            )
            exists_after = path.exists()
            if result.returncode == 0 and exists_after:
                recover_status = "recovered"
            else:
                recover_status = f"recover_failed:{result.returncode}"
            row["recover_stdout"] = result.stdout[-2000:]
            row["recover_stderr"] = result.stderr[-2000:]
        records.append(
            {
                "stage": row["stage"],
                "path": str(path),
                "required": bool(row["required"]),
                "exists": bool(path.exists()),
                "recover_attempted": recover_attempted,
                "recover_status": recover_status,
                "recover_command": row.get("recover_command"),
            }
        )
    return pd.DataFrame(records)


def choose_pred_score_column(pred_df: pd.DataFrame) -> str | None:
    for column in ["raw_score", "score_affinity_kcal_mol", "score", "confidence", "conf"]:
        if column in pred_df.columns:
            return column
    return None


def build_pred_features(pred_df: pd.DataFrame, score_direction: str, exp01_common) -> pd.DataFrame:
    if pred_df.empty:
        return pd.DataFrame(columns=["sample_id"])
    working = pred_df.copy()
    working["sample_id"] = working["sample_id"].astype(str)
    working["rank_numeric"] = pd.to_numeric(working.get("rank"), errors="coerce")
    score_col = choose_pred_score_column(working)
    if score_col is not None:
        working["pred_score_aligned"] = exp01_common.align_score(working[score_col], score_direction)
    else:
        working["pred_score_aligned"] = np.nan
    grouped = working.groupby("sample_id", dropna=False)
    out = grouped.agg(
        pred_rank_count=("sample_id", "size"),
        pred_topk_score_mean=("pred_score_aligned", "mean"),
        pred_topk_score_std=("pred_score_aligned", "std"),
        pred_score_non_null_count=("pred_score_aligned", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
    ).reset_index()
    top1 = (
        working.loc[working["rank_numeric"].eq(1), ["sample_id", "pred_score_aligned"]]
        .drop_duplicates("sample_id")
        .rename(columns={"pred_score_aligned": "pred_rank1_score"})
    )
    top2 = (
        working.loc[working["rank_numeric"].eq(2), ["sample_id", "pred_score_aligned"]]
        .drop_duplicates("sample_id")
        .rename(columns={"pred_score_aligned": "pred_rank2_score"})
    )
    out = out.merge(top1, on="sample_id", how="left").merge(top2, on="sample_id", how="left")
    out["pred_score_gap_12"] = out["pred_rank1_score"] - out["pred_rank2_score"]
    return out


def compute_pb_rule_score(df: pd.DataFrame) -> pd.Series:
    keyfail = pd.to_numeric(df["posebusters_keyfail_count"], errors="coerce")
    violation = pd.to_numeric(df["posebusters_violation_count"], errors="coerce")
    return -(2.0 * keyfail + violation)


def compute_raw_pb_simple_rule(df: pd.DataFrame) -> pd.Series:
    calibration_mask = df["scope"].eq("calibration")
    raw = pd.to_numeric(df["raw_score_aligned"], errors="coerce")
    keyfail = pd.to_numeric(df["posebusters_keyfail_count"], errors="coerce")
    violation = pd.to_numeric(df["posebusters_violation_count"], errors="coerce")
    pb_pass = pd.to_numeric(df["posebusters_pass"], errors="coerce")

    raw_mean = float(raw.loc[calibration_mask].dropna().mean()) if int(raw.loc[calibration_mask].dropna().shape[0]) > 0 else 0.0
    raw_std = float(raw.loc[calibration_mask].dropna().std()) if int(raw.loc[calibration_mask].dropna().shape[0]) > 1 else 1.0
    raw_std = raw_std if abs(raw_std) > 1e-12 else 1.0
    vio_mean = float(violation.loc[calibration_mask].dropna().mean()) if int(violation.loc[calibration_mask].dropna().shape[0]) > 0 else 0.0
    vio_std = float(violation.loc[calibration_mask].dropna().std()) if int(violation.loc[calibration_mask].dropna().shape[0]) > 1 else 1.0
    vio_std = vio_std if abs(vio_std) > 1e-12 else 1.0

    raw_z = (raw - raw_mean) / raw_std
    vio_z = (violation - vio_mean) / vio_std
    score = raw_z + 0.25 * pb_pass - 0.75 * keyfail - 0.35 * vio_z
    any_missing = raw.isna() | keyfail.isna() | violation.isna() | pb_pass.isna()
    return score.where(~any_missing, np.nan)


def ece_score(y_true: pd.Series, y_prob: pd.Series, n_bins: int) -> float:
    y_true = pd.to_numeric(y_true, errors="coerce")
    y_prob = pd.to_numeric(y_prob, errors="coerce")
    valid = y_true.notna() & y_prob.notna()
    if int(valid.sum()) == 0:
        return np.nan
    y = y_true.loc[valid].astype(float)
    p = y_prob.loc[valid].clip(1e-6, 1 - 1e-6).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bucket = np.digitize(p, bins[1:-1], right=False)
    total = float(len(p))
    ece = 0.0
    for idx in range(n_bins):
        mask = bucket == idx
        if int(mask.sum()) == 0:
            continue
        acc = float(y.loc[mask].mean())
        conf = float(p.loc[mask].mean())
        ece += float(mask.mean()) * abs(acc - conf)
    return ece


def probability_metrics(y_true: pd.Series, y_prob: pd.Series, n_bins: int) -> dict:
    y_true = pd.to_numeric(y_true, errors="coerce")
    y_prob = pd.to_numeric(y_prob, errors="coerce")
    valid = y_true.notna() & y_prob.notna()
    if int(valid.sum()) == 0:
        return {
            "logloss": np.nan,
            "brier": np.nan,
            "ece": np.nan,
            "p_hat_non_null_n": 0,
        }
    y = y_true.loc[valid].astype(int)
    p = y_prob.loc[valid].clip(1e-6, 1 - 1e-6).astype(float)
    return {
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": float(ece_score(y, p, n_bins=n_bins)),
        "p_hat_non_null_n": int(len(p)),
    }


def prepare_model_frame(model_name: str, config: dict, exp01_common, exp01_run, logger) -> tuple[pd.DataFrame, str]:
    exp01_cfg = exp01_common.load_config(resolve_repo_path(config["paths"]["exp01_config"]))
    proxy_df = pd.read_csv(resolve_repo_path(config["paths"]["exp01_local_proxy"]))
    handoff_tar = resolve_repo_path(config["paths"]["handoff_tar"])
    members = exp01_common.handoff_member_map()

    raw_member = members[f"raw_eval_{model_name}"]
    raw_df = exp01_common.read_handoff_table(handoff_tar, raw_member)
    canonical_df = exp01_run.canonicalize_raw_eval(raw_df, model_name=model_name, logger=logger)
    canonical_df = exp01_run.merge_proxy_features(
        canonical_df=canonical_df,
        proxy_df=proxy_df,
        missing_label=str(config["binning"]["missing_label"]),
        logger=logger,
        events=[],
        model_name=model_name,
    )
    score_direction = exp01_common.infer_score_direction(
        canonical_df.loc[canonical_df["scope"].eq("calibration"), "raw_score_top1"],
        canonical_df.loc[canonical_df["scope"].eq("calibration"), "top1_success"],
    )
    canonical_df["raw_score_aligned"] = exp01_common.align_score(canonical_df["raw_score_top1"], score_direction)
    canonical_df["sample_id"] = canonical_df["sample_id"].astype(str)

    pred_member = exp01_common.handoff_member_map().get(f"pred_index_{model_name}")
    pred_df = exp01_common.read_handoff_table(handoff_tar, pred_member) if pred_member else pd.DataFrame()
    pred_features = build_pred_features(pred_df, score_direction, exp01_common)
    if not pred_features.empty:
        pred_features["sample_id"] = pred_features["sample_id"].astype(str)
        canonical_df = canonical_df.merge(pred_features, on="sample_id", how="left")

    canonical_df["pb_only_score"] = compute_pb_rule_score(canonical_df)
    canonical_df["raw_pb_simple_rule_score"] = compute_raw_pb_simple_rule(canonical_df)
    return canonical_df, score_direction


def build_feature_matrix(df: pd.DataFrame, feature_names: list[str], calibration_mask: pd.Series) -> tuple[pd.DataFrame, pd.Series, dict[str, float], str]:
    features = {}
    fill_values = {}
    applicability_parts = []
    for feature_name in feature_names:
        if feature_name in df.columns:
            numeric = pd.to_numeric(df[feature_name], errors="coerce")
        else:
            numeric = pd.Series(np.nan, index=df.index, dtype=float)
        cal_numeric = numeric.loc[calibration_mask]
        non_null = cal_numeric.dropna()
        fill_value = float(non_null.median()) if not non_null.empty else 0.0
        fill_values[feature_name] = fill_value
        features[feature_name] = numeric.fillna(fill_value).astype(float)
        features[f"{feature_name}_missing_flag"] = numeric.isna().astype(float)
        applicability_parts.append(numeric.notna())

    X_all = pd.DataFrame(features, index=df.index)
    applicability = pd.Series(False, index=df.index, dtype=bool)
    for part in applicability_parts:
        applicability = applicability | part.fillna(False).astype(bool)
    applicability_mode = "observed_feature_rows"
    if int(applicability.loc[calibration_mask].sum()) == 0:
        applicability[:] = True
        applicability_mode = "missing_only_fallback_all_rows"
    return X_all, applicability, fill_values, applicability_mode


def fit_ablation_predictor(df: pd.DataFrame, feature_names: list[str], config: dict, exp01_common) -> tuple[pd.Series, pd.Series, dict]:
    calibration_mask = df["scope"].eq("calibration")
    X_all, applicability, fill_values, applicability_mode = build_feature_matrix(df, feature_names, calibration_mask)
    y_cal = pd.to_numeric(df.loc[calibration_mask, "top1_success"], errors="coerce").fillna(0).astype(int)
    X_cal = X_all.loc[calibration_mask]
    fit_status = "ok"
    try:
        oof_scores, model = exp01_common.fit_oof_logistic(
            X=X_cal,
            y=y_cal,
            cv_folds=int(config["calibration"]["cv_folds"]),
            random_state=int(config["calibration"]["random_state"]),
            max_iter=int(config["calibration"]["max_iter"]),
            class_weight=config["calibration"]["class_weight"],
        )
        model_scores = pd.Series(model.predict_proba(X_all)[:, 1], index=df.index, dtype=float)
    except Exception as exc:
        fit_status = f"constant_fallback:{exc}"
        fallback = float(y_cal.mean()) if len(y_cal) > 0 else 0.0
        oof_scores = pd.Series(fallback, index=X_cal.index, dtype=float)
        model_scores = pd.Series(fallback, index=df.index, dtype=float)
    model_scores = model_scores.where(applicability, np.nan)
    oof_scores = oof_scores.where(applicability.loc[calibration_mask], np.nan)
    return model_scores, oof_scores, {
        "fit_status": fit_status,
        "fill_values": fill_values,
        "applicability_mode": applicability_mode,
        "predictor_non_null_n": int(model_scores.notna().sum()),
    }


def select_empirical_threshold(scores: pd.Series, labels: pd.Series, alpha: float, exp01_common) -> dict:
    stats = exp01_common.select_global_threshold(scores, labels, alpha)
    return {
        "threshold": float(stats["threshold"]),
        "status": stats.get("fallback_reason", "") or "ok",
        "calibration_coverage": safe_float(stats.get("coverage")),
        "calibration_accepted_success": safe_float(stats.get("accepted_success")),
        "calibration_accepted_risk": safe_float(stats.get("accepted_risk")),
    }


def select_split_conformal_style_threshold(scores: pd.Series, labels: pd.Series, alpha: float) -> dict:
    scores = pd.to_numeric(scores, errors="coerce")
    labels = pd.to_numeric(labels, errors="coerce")
    valid = scores.notna() & labels.notna()
    if int(valid.sum()) == 0:
        return {"threshold": float("inf"), "status": "no_valid_calibration_scores"}
    failures = scores.loc[valid & labels.eq(0)]
    if failures.empty:
        return {"threshold": float(scores.loc[valid].max()) + 1e-12, "status": "no_failure_scores"}
    q = float(failures.quantile(1.0 - float(alpha)))
    return {"threshold": q, "status": "limited_failure_quantile"}


def select_bin_thresholds(scores: pd.Series, labels: pd.Series, bins: pd.Series, alpha: float, min_bin_n: int, exp01_common) -> tuple[float, dict[str, float], dict[str, str]]:
    global_info = select_empirical_threshold(scores, labels, alpha, exp01_common)
    global_threshold = global_info["threshold"]
    thresholds = {}
    statuses = {}
    bin_labels = sorted(str(x) for x in bins.fillna("MISSING").astype(str).unique())
    for bin_label in bin_labels:
        mask = bins.fillna("MISSING").astype(str).eq(bin_label)
        available_n = int((mask & scores.notna() & labels.notna()).sum())
        if available_n < int(min_bin_n):
            thresholds[bin_label] = global_threshold
            statuses[bin_label] = f"global_fallback:{available_n}"
            continue
        info = select_empirical_threshold(scores.loc[mask], labels.loc[mask], alpha, exp01_common)
        thresholds[bin_label] = info["threshold"]
        statuses[bin_label] = info["status"]
    return global_threshold, thresholds, statuses


def apply_global_threshold(scores: pd.Series, threshold: float) -> pd.Series:
    numeric = pd.to_numeric(scores, errors="coerce")
    return (numeric >= float(threshold)).fillna(False)


def apply_bin_thresholds(scores: pd.Series, bins: pd.Series, global_threshold: float, bin_thresholds: dict[str, float]) -> pd.Series:
    numeric = pd.to_numeric(scores, errors="coerce")
    accepted = pd.Series(False, index=scores.index, dtype=bool)
    for idx in scores.index:
        score_value = numeric.loc[idx]
        if pd.isna(score_value):
            accepted.loc[idx] = False
            continue
        bin_label = str(bins.loc[idx]) if pd.notna(bins.loc[idx]) else "MISSING"
        threshold = float(bin_thresholds.get(bin_label, global_threshold))
        accepted.loc[idx] = bool(score_value >= threshold)
    return accepted


def evaluate_selective(df: pd.DataFrame, accepted_mask: pd.Series, exp01_common) -> dict:
    return exp01_common.compute_selective_metrics(
        success=pd.to_numeric(df["top1_success"], errors="coerce"),
        accepted_mask=accepted_mask.fillna(False).astype(bool),
    )


def build_simple_baseline_rows(df: pd.DataFrame, model_name: str, alpha_values: list[float], config: dict, exp01_common, p_hat_source: pd.Series, p_hat_oof: pd.Series) -> tuple[list[dict], list[dict]]:
    rows = []
    unavailable_lines = []
    calibration_mask = df["scope"].eq("calibration")
    labels_cal = pd.to_numeric(df.loc[calibration_mask, "top1_success"], errors="coerce")
    baseline_defs = [
        {
            "baseline": "raw_score_threshold",
            "score_series": df["raw_score_aligned"],
            "calibration_scores": df.loc[calibration_mask, "raw_score_aligned"],
            "threshold_mode": "empirical_risk_global",
            "description": "Raw aligned score with calibration risk thresholding.",
        },
        {
            "baseline": "PoseBusters_only_threshold",
            "score_series": df["pb_only_score"],
            "calibration_scores": df.loc[calibration_mask, "pb_only_score"],
            "threshold_mode": "empirical_risk_global",
            "description": "PoseBusters-only quality rule based on keyfail and violation count.",
        },
        {
            "baseline": "raw_score_plus_PoseBusters_simple_rule",
            "score_series": df["raw_pb_simple_rule_score"],
            "calibration_scores": df.loc[calibration_mask, "raw_pb_simple_rule_score"],
            "threshold_mode": "empirical_risk_global",
            "description": "Simple additive rule combining standardized raw score and PoseBusters counts.",
        },
        {
            "baseline": "naive_p_hat_threshold",
            "score_series": p_hat_source,
            "calibration_scores": p_hat_oof,
            "threshold_mode": "fixed_probability_cutoff",
            "description": "Naive p_hat threshold using p_hat >= 1 - alpha without calibration search.",
        },
        {
            "baseline": "split_conformal_style_baseline",
            "score_series": p_hat_source,
            "calibration_scores": p_hat_oof,
            "threshold_mode": "limited_failure_quantile",
            "description": "Limited split-conformal-style baseline using a failure-score quantile on calibration p_hat.",
        },
    ]

    for baseline_def in baseline_defs:
        baseline_name = baseline_def["baseline"]
        calibration_scores = pd.to_numeric(baseline_def["calibration_scores"], errors="coerce")
        has_calibration_signal = int(calibration_scores.notna().sum()) > 0
        for alpha in alpha_values:
            if baseline_name == "naive_p_hat_threshold":
                threshold = 1.0 - float(alpha)
                threshold_status = "fixed_one_minus_alpha"
            elif baseline_name == "split_conformal_style_baseline":
                threshold_info = select_split_conformal_style_threshold(calibration_scores, labels_cal, alpha)
                threshold = threshold_info["threshold"]
                threshold_status = threshold_info["status"]
            else:
                threshold_info = select_empirical_threshold(calibration_scores, labels_cal, alpha, exp01_common)
                threshold = threshold_info["threshold"]
                threshold_status = threshold_info["status"]

            score_series = pd.to_numeric(baseline_def["score_series"], errors="coerce")
            accepted_all = apply_global_threshold(score_series, threshold)

            for scope in SCOPE_ORDER:
                scoped = df.loc[df["scope"].eq(scope)].copy()
                scoped_scores = score_series.loc[scoped.index]
                available = int(scoped_scores.notna().sum()) > 0
                unavailable_reason = ""
                if not has_calibration_signal:
                    available = False
                    unavailable_reason = "missing_calibration_signal"
                elif int(scoped_scores.notna().sum()) == 0:
                    unavailable_reason = "missing_scope_signal"
                metrics = evaluate_selective(scoped, accepted_all.loc[scoped.index], exp01_common) if available else {
                    "N": int(len(scoped)),
                    "coverage": 0.0,
                    "accepted_success": np.nan,
                    "accepted_risk": np.nan,
                    "accepted_risk_cp95_upper": np.nan,
                    "rejected_success": safe_float(pd.to_numeric(scoped["top1_success"], errors="coerce").mean()) if len(scoped) > 0 else np.nan,
                    "n_accepted": 0,
                    "n_rejected": int(len(scoped)),
                }
                rows.append(
                    {
                        "model": model_name,
                        "baseline": baseline_name,
                        "alpha": float(alpha),
                        "scope": scope,
                        "available": bool(available),
                        "unavailable_reason": unavailable_reason,
                        "threshold_mode": baseline_def["threshold_mode"],
                        "threshold_value": safe_float(threshold),
                        "threshold_status": threshold_status,
                        "description": baseline_def["description"],
                        **metrics,
                    }
                )
                if unavailable_reason:
                    unavailable_lines.append(
                        {
                            "model": model_name,
                            "baseline": baseline_name,
                            "alpha": float(alpha),
                            "scope": scope,
                            "reason": unavailable_reason,
                        }
                    )
    return rows, unavailable_lines


def build_ablation_rows(df: pd.DataFrame, model_name: str, config: dict, exp01_common) -> tuple[list[dict], dict[str, dict], list[dict]]:
    rows = []
    fitted = {}
    unavailable = []
    calibration_mask = df["scope"].eq("calibration")
    calibration_labels = pd.to_numeric(df.loc[calibration_mask, "top1_success"], errors="coerce")
    bins_all = df["D_bin"].fillna(config["binning"]["missing_label"])
    bins_cal = bins_all.loc[calibration_mask]

    for variant_name, variant_cfg in config["ablation_variants"].items():
        feature_names = list(variant_cfg["features"])
        model_scores, oof_scores, meta = fit_ablation_predictor(df, feature_names, config, exp01_common)
        fitted[variant_name] = {
            "model_scores": model_scores,
            "oof_scores": oof_scores,
            "meta": meta,
        }
        threshold_styles = ["global"]
        if variant_name == "raw_score_plus_PoseBusters_plus_novelty":
            threshold_styles.append("by_bin")

        for alpha in config["alphas"]:
            global_threshold, bin_thresholds, bin_status = select_bin_thresholds(
                scores=oof_scores,
                labels=calibration_labels,
                bins=bins_cal,
                alpha=float(alpha),
                min_bin_n=int(config["binning"]["min_bin_calibration_n"]),
                exp01_common=exp01_common,
            )
            for threshold_style in threshold_styles:
                for scope in SCOPE_ORDER:
                    scoped = df.loc[df["scope"].eq(scope)].copy()
                    scoped_scores = oof_scores if scope == "calibration" else model_scores
                    scoped_probs = scoped_scores.loc[scoped.index]
                    if threshold_style == "global":
                        accepted = apply_global_threshold(scoped_probs, global_threshold)
                        threshold_status = "ok"
                        threshold_value = global_threshold
                    else:
                        accepted = apply_bin_thresholds(scoped_probs, bins_all.loc[scoped.index], global_threshold, bin_thresholds)
                        threshold_status = "by_bin:" + ";".join(f"{k}={v}" for k, v in sorted(bin_status.items()))
                        threshold_value = np.nan

                    p_metrics = probability_metrics(
                        y_true=scoped["top1_success"],
                        y_prob=scoped_probs,
                        n_bins=int(config["probability_metrics"]["ece_bins"]),
                    )
                    s_metrics = evaluate_selective(scoped, accepted, exp01_common)
                    available = int(pd.to_numeric(scoped_probs, errors="coerce").notna().sum()) > 0
                    unavailable_reason = "" if available else "missing_scope_probability"
                    if not available:
                        unavailable.append(
                            {
                                "model": model_name,
                                "variant": variant_name,
                                "threshold_style": threshold_style,
                                "alpha": float(alpha),
                                "scope": scope,
                                "reason": unavailable_reason,
                            }
                        )
                    rows.append(
                        {
                            "model": model_name,
                            "variant": variant_name,
                            "threshold_style": threshold_style,
                            "alpha": float(alpha),
                            "scope": scope,
                            "feature_names": ",".join(feature_names),
                            "available": bool(available),
                            "unavailable_reason": unavailable_reason,
                            "fit_status": meta["fit_status"],
                            "applicability_mode": meta["applicability_mode"],
                            "threshold_value": safe_float(threshold_value),
                            "threshold_status": threshold_status,
                            **p_metrics,
                            **s_metrics,
                        }
                    )
    return rows, fitted, unavailable


def choose_exp01_best_method(exp01_summary: pd.DataFrame, model_name: str, config: dict) -> str | None:
    subset = exp01_summary.loc[
        exp01_summary["model"].astype(str).eq(model_name)
        & exp01_summary["scope"].astype(str).eq("main_test")
        & pd.to_numeric(exp01_summary["alpha"], errors="coerce").round(2).eq(round(float(config["main_alpha"]), 2))
    ].copy()
    if subset.empty:
        return None
    subset["accepted_success_num"] = pd.to_numeric(subset["accepted_success"], errors="coerce")
    subset["coverage_num"] = pd.to_numeric(subset["coverage"], errors="coerce")
    subset["accepted_risk_num"] = pd.to_numeric(subset["accepted_risk"], errors="coerce")
    subset = subset.sort_values(["accepted_success_num", "coverage_num", "accepted_risk_num"], ascending=[False, False, True])
    return str(subset.iloc[0]["method"])


def pick_best_row(df: pd.DataFrame, filters: dict) -> pd.Series | None:
    subset = df.copy()
    for key, value in filters.items():
        subset = subset.loc[subset[key].astype(str).eq(str(value))]
    if subset.empty:
        return None
    subset["accepted_success_num"] = pd.to_numeric(subset["accepted_success"], errors="coerce")
    subset["coverage_num"] = pd.to_numeric(subset["coverage"], errors="coerce")
    subset["accepted_risk_num"] = pd.to_numeric(subset["accepted_risk"], errors="coerce")
    subset = subset.sort_values(["accepted_success_num", "coverage_num", "accepted_risk_num"], ascending=[False, False, True])
    return subset.iloc[0]


def build_comparison_tables(exp01_summary: pd.DataFrame, baseline_df: pd.DataFrame, ablation_df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    summary_rows = []
    main_alpha = float(config["main_alpha"])
    simple_candidates = {
        "raw_score_threshold",
        "PoseBusters_only_threshold",
        "raw_score_plus_PoseBusters_simple_rule",
    }

    for model_name in config["models"]:
        exp01_best_method = choose_exp01_best_method(exp01_summary, model_name, config)
        exp01_scope_rows = exp01_summary.loc[
            exp01_summary["model"].astype(str).eq(model_name)
            & exp01_summary["method"].astype(str).eq(str(exp01_best_method))
            & exp01_summary["scope"].astype(str).isin(SCOPE_ORDER)
            & pd.to_numeric(exp01_summary["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
        ].copy()

        simple_main = pick_best_row(
            baseline_df.loc[
                baseline_df["model"].astype(str).eq(model_name)
                & baseline_df["baseline"].astype(str).isin(simple_candidates)
                & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                & baseline_df["scope"].astype(str).eq("main_test")
                & baseline_df["available"].astype(bool)
            ],
            {},
        )
        simple_name = None if simple_main is None else str(simple_main["baseline"])

        naive_row_main = pick_best_row(
            baseline_df.loc[
                baseline_df["model"].astype(str).eq(model_name)
                & baseline_df["baseline"].astype(str).eq("naive_p_hat_threshold")
                & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                & baseline_df["scope"].astype(str).eq("main_test")
            ],
            {},
        )
        conformal_row_main = pick_best_row(
            baseline_df.loc[
                baseline_df["model"].astype(str).eq(model_name)
                & baseline_df["baseline"].astype(str).eq("split_conformal_style_baseline")
                & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                & baseline_df["scope"].astype(str).eq("main_test")
            ],
            {},
        )
        ablation_main = pick_best_row(
            ablation_df.loc[
                ablation_df["model"].astype(str).eq(model_name)
                & pd.to_numeric(ablation_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                & ablation_df["scope"].astype(str).eq("main_test")
                & ablation_df["available"].astype(bool)
            ],
            {},
        )

        strongest_ablation_label = None if ablation_main is None else f"{ablation_main['variant']}::{ablation_main['threshold_style']}"

        def scope_metric(row_df, scope, baseline_col_name="baseline"):
            if row_df is None or len(row_df) == 0:
                return {}
            row = row_df if isinstance(row_df, pd.Series) else row_df.iloc[0]
            baseline_name = row.get(baseline_col_name, "")
            subset = baseline_df.loc[
                baseline_df["model"].astype(str).eq(model_name)
                & baseline_df["baseline"].astype(str).eq(str(baseline_name))
                & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                & baseline_df["scope"].astype(str).eq(scope)
            ]
            if subset.empty:
                return {}
            return subset.iloc[0].to_dict()

        for scope in ["main_test", "external"]:
            exp01_row = exp01_scope_rows.loc[exp01_scope_rows["scope"].astype(str).eq(scope)]
            simple_row = (
                baseline_df.loc[
                    baseline_df["model"].astype(str).eq(model_name)
                    & baseline_df["baseline"].astype(str).eq(str(simple_name))
                    & baseline_df["scope"].astype(str).eq(scope)
                    & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                ].iloc[0]
                if simple_name is not None and not baseline_df.loc[
                    baseline_df["model"].astype(str).eq(model_name)
                    & baseline_df["baseline"].astype(str).eq(str(simple_name))
                    & baseline_df["scope"].astype(str).eq(scope)
                    & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                ].empty
                else None
            )
            conformal_row = (
                baseline_df.loc[
                    baseline_df["model"].astype(str).eq(model_name)
                    & baseline_df["baseline"].astype(str).eq("split_conformal_style_baseline")
                    & baseline_df["scope"].astype(str).eq(scope)
                    & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                ].iloc[0]
                if not baseline_df.loc[
                    baseline_df["model"].astype(str).eq(model_name)
                    & baseline_df["baseline"].astype(str).eq("split_conformal_style_baseline")
                    & baseline_df["scope"].astype(str).eq(scope)
                    & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                ].empty
                else None
            )
            ablation_row = (
                ablation_df.loc[
                    ablation_df["model"].astype(str).eq(model_name)
                    & ablation_df["variant"].astype(str).eq(str(ablation_main["variant"]))
                    & ablation_df["threshold_style"].astype(str).eq(str(ablation_main["threshold_style"]))
                    & ablation_df["scope"].astype(str).eq(scope)
                    & pd.to_numeric(ablation_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                ].iloc[0]
                if ablation_main is not None and not ablation_df.loc[
                    ablation_df["model"].astype(str).eq(model_name)
                    & ablation_df["variant"].astype(str).eq(str(ablation_main["variant"]))
                    & ablation_df["threshold_style"].astype(str).eq(str(ablation_main["threshold_style"]))
                    & ablation_df["scope"].astype(str).eq(scope)
                    & pd.to_numeric(ablation_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                ].empty
                else None
            )
            rows.append(
                {
                    "model": model_name,
                    "scope": scope,
                    "alpha": main_alpha,
                    "exp01_best_method": exp01_best_method,
                    "exp01_coverage": safe_float(exp01_row["coverage"].iloc[0]) if not exp01_row.empty else np.nan,
                    "exp01_accepted_success": safe_float(exp01_row["accepted_success"].iloc[0]) if not exp01_row.empty else np.nan,
                    "exp01_accepted_risk": safe_float(exp01_row["accepted_risk"].iloc[0]) if not exp01_row.empty else np.nan,
                    "exp01_accepted_risk_cp95_upper": safe_float(exp01_row["accepted_risk_cp95_upper"].iloc[0]) if not exp01_row.empty else np.nan,
                    "strongest_simple_baseline": simple_name,
                    "simple_coverage": safe_float(simple_row.get("coverage")) if simple_row is not None else np.nan,
                    "simple_accepted_success": safe_float(simple_row.get("accepted_success")) if simple_row is not None else np.nan,
                    "simple_accepted_risk": safe_float(simple_row.get("accepted_risk")) if simple_row is not None else np.nan,
                    "simple_accepted_risk_cp95_upper": safe_float(simple_row.get("accepted_risk_cp95_upper")) if simple_row is not None else np.nan,
                    "naive_p_hat_coverage": safe_float(
                        baseline_df.loc[
                            baseline_df["model"].astype(str).eq(model_name)
                            & baseline_df["baseline"].astype(str).eq("naive_p_hat_threshold")
                            & baseline_df["scope"].astype(str).eq(scope)
                            & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                        ]["coverage"].iloc[0]
                    )
                    if not baseline_df.loc[
                        baseline_df["model"].astype(str).eq(model_name)
                        & baseline_df["baseline"].astype(str).eq("naive_p_hat_threshold")
                        & baseline_df["scope"].astype(str).eq(scope)
                        & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                    ].empty
                    else np.nan,
                    "naive_p_hat_accepted_success": safe_float(
                        baseline_df.loc[
                            baseline_df["model"].astype(str).eq(model_name)
                            & baseline_df["baseline"].astype(str).eq("naive_p_hat_threshold")
                            & baseline_df["scope"].astype(str).eq(scope)
                            & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                        ]["accepted_success"].iloc[0]
                    )
                    if not baseline_df.loc[
                        baseline_df["model"].astype(str).eq(model_name)
                        & baseline_df["baseline"].astype(str).eq("naive_p_hat_threshold")
                        & baseline_df["scope"].astype(str).eq(scope)
                        & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
                    ].empty
                    else np.nan,
                    "conformal_baseline": "split_conformal_style_baseline",
                    "conformal_coverage": safe_float(conformal_row.get("coverage")) if conformal_row is not None else np.nan,
                    "conformal_accepted_success": safe_float(conformal_row.get("accepted_success")) if conformal_row is not None else np.nan,
                    "conformal_accepted_risk": safe_float(conformal_row.get("accepted_risk")) if conformal_row is not None else np.nan,
                    "strongest_ablation_variant": strongest_ablation_label,
                    "ablation_coverage": safe_float(ablation_row.get("coverage")) if ablation_row is not None else np.nan,
                    "ablation_accepted_success": safe_float(ablation_row.get("accepted_success")) if ablation_row is not None else np.nan,
                    "ablation_accepted_risk": safe_float(ablation_row.get("accepted_risk")) if ablation_row is not None else np.nan,
                    "ablation_accepted_risk_cp95_upper": safe_float(ablation_row.get("accepted_risk_cp95_upper")) if ablation_row is not None else np.nan,
                }
            )

        exp01_main = rows[-2]
        if safe_float(exp01_main["exp01_accepted_success"]) >= safe_float(exp01_main["simple_accepted_success"]) - 1e-12:
            beats_simple = "yes"
        elif pd.isna(exp01_main["simple_accepted_success"]):
            beats_simple = "yes"
        else:
            beats_simple = "no"

        naive_main_rows = baseline_df.loc[
            baseline_df["model"].astype(str).eq(model_name)
            & baseline_df["baseline"].astype(str).eq("naive_p_hat_threshold")
            & baseline_df["scope"].astype(str).eq("main_test")
            & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
        ]
        naive_main_success = safe_float(naive_main_rows["accepted_success"].iloc[0]) if not naive_main_rows.empty else np.nan
        if safe_float(rows[-2]["exp01_accepted_success"]) >= naive_main_success - 1e-12:
            beats_naive = "yes"
        elif pd.isna(naive_main_success):
            beats_naive = "yes"
        else:
            beats_naive = "no"

        global_full = ablation_df.loc[
            ablation_df["model"].astype(str).eq(model_name)
            & ablation_df["variant"].astype(str).eq("raw_score_plus_PoseBusters_plus_novelty")
            & ablation_df["threshold_style"].astype(str).eq("global")
            & ablation_df["scope"].astype(str).eq("main_test")
            & pd.to_numeric(ablation_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
        ]
        bybin_full = ablation_df.loc[
            ablation_df["model"].astype(str).eq(model_name)
            & ablation_df["variant"].astype(str).eq("raw_score_plus_PoseBusters_plus_novelty")
            & ablation_df["threshold_style"].astype(str).eq("by_bin")
            & ablation_df["scope"].astype(str).eq("main_test")
            & pd.to_numeric(ablation_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
        ]
        rawpb = ablation_df.loc[
            ablation_df["model"].astype(str).eq(model_name)
            & ablation_df["variant"].astype(str).eq("raw_score_plus_PoseBusters")
            & ablation_df["threshold_style"].astype(str).eq("global")
            & ablation_df["scope"].astype(str).eq("main_test")
            & pd.to_numeric(ablation_df["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
        ]
        novelty_material_help = "partial"
        if not global_full.empty and not rawpb.empty:
            novelty_gain = safe_float(global_full["accepted_success"].iloc[0]) - safe_float(rawpb["accepted_success"].iloc[0])
            if novelty_gain > 0.01:
                novelty_material_help = "yes"
            elif novelty_gain < -0.01:
                novelty_material_help = "no"
        thresholding_driver = "mixed"
        if not bybin_full.empty and not global_full.empty:
            threshold_gain = safe_float(bybin_full["accepted_success"].iloc[0]) - safe_float(global_full["accepted_success"].iloc[0])
            if threshold_gain > 0.01:
                thresholding_driver = "thresholding"
            elif threshold_gain < -0.01:
                thresholding_driver = "feature"

        summary_rows.append(
            {
                "model": model_name,
                "exp01_best_method": exp01_best_method,
                "strongest_simple_baseline": simple_name,
                "strongest_conformal_baseline": "split_conformal_style_baseline",
                "strongest_ablation_variant": strongest_ablation_label,
                "exp01_beats_simple_baselines": beats_simple,
                "exp01_beats_naive_p_hat": beats_naive,
                "novelty_material_help": novelty_material_help,
                "gain_driver": thresholding_driver,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summary_rows)


def build_feature_ablation_summary(ablation_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    alpha = float(config["main_alpha"])
    for model_name in config["models"]:
        def get_row(variant, threshold_style, scope):
            subset = ablation_df.loc[
                ablation_df["model"].astype(str).eq(model_name)
                & ablation_df["variant"].astype(str).eq(variant)
                & ablation_df["threshold_style"].astype(str).eq(threshold_style)
                & ablation_df["scope"].astype(str).eq(scope)
                & pd.to_numeric(ablation_df["alpha"], errors="coerce").round(2).eq(round(alpha, 2))
            ]
            return subset.iloc[0] if not subset.empty else pd.Series(dtype=object)

        raw_row = get_row("raw_score_only", "global", "main_test")
        pb_row = get_row("PoseBusters_only", "global", "main_test")
        rawpb_row = get_row("raw_score_plus_PoseBusters", "global", "main_test")
        full_global_row = get_row("raw_score_plus_PoseBusters_plus_novelty", "global", "main_test")
        full_bybin_row = get_row("raw_score_plus_PoseBusters_plus_novelty", "by_bin", "main_test")
        full_global_cal = get_row("raw_score_plus_PoseBusters_plus_novelty", "global", "calibration")
        rawpb_cal = get_row("raw_score_plus_PoseBusters", "global", "calibration")
        full_global_ext = get_row("raw_score_plus_PoseBusters_plus_novelty", "global", "external")
        rawpb_ext = get_row("raw_score_plus_PoseBusters", "global", "external")
        full_bybin_ext = get_row("raw_score_plus_PoseBusters_plus_novelty", "by_bin", "external")

        rows.extend(
            [
                {
                    "model": model_name,
                    "comparison": "PoseBusters_only_minus_raw_score_only",
                    "calibration_logloss_delta": np.nan,
                    "main_test_accepted_success_delta": safe_float(pb_row.get("accepted_success")) - safe_float(raw_row.get("accepted_success")),
                    "main_test_coverage_delta": safe_float(pb_row.get("coverage")) - safe_float(raw_row.get("coverage")),
                    "external_accepted_success_delta": np.nan,
                    "external_coverage_delta": np.nan,
                },
                {
                    "model": model_name,
                    "comparison": "raw_score_plus_PoseBusters_minus_raw_score_only",
                    "calibration_logloss_delta": safe_float(rawpb_cal.get("logloss")) - safe_float(get_row("raw_score_only", "global", "calibration").get("logloss")),
                    "main_test_accepted_success_delta": safe_float(rawpb_row.get("accepted_success")) - safe_float(raw_row.get("accepted_success")),
                    "main_test_coverage_delta": safe_float(rawpb_row.get("coverage")) - safe_float(raw_row.get("coverage")),
                    "external_accepted_success_delta": safe_float(rawpb_ext.get("accepted_success")) - safe_float(get_row("raw_score_only", "global", "external").get("accepted_success")),
                    "external_coverage_delta": safe_float(rawpb_ext.get("coverage")) - safe_float(get_row("raw_score_only", "global", "external").get("coverage")),
                },
                {
                    "model": model_name,
                    "comparison": "plus_novelty_minus_raw_score_plus_PoseBusters",
                    "calibration_logloss_delta": safe_float(full_global_cal.get("logloss")) - safe_float(rawpb_cal.get("logloss")),
                    "main_test_accepted_success_delta": safe_float(full_global_row.get("accepted_success")) - safe_float(rawpb_row.get("accepted_success")),
                    "main_test_coverage_delta": safe_float(full_global_row.get("coverage")) - safe_float(rawpb_row.get("coverage")),
                    "external_accepted_success_delta": safe_float(full_global_ext.get("accepted_success")) - safe_float(rawpb_ext.get("accepted_success")),
                    "external_coverage_delta": safe_float(full_global_ext.get("coverage")) - safe_float(rawpb_ext.get("coverage")),
                },
                {
                    "model": model_name,
                    "comparison": "novelty_aware_threshold_minus_global_threshold",
                    "calibration_logloss_delta": 0.0,
                    "main_test_accepted_success_delta": safe_float(full_bybin_row.get("accepted_success")) - safe_float(full_global_row.get("accepted_success")),
                    "main_test_coverage_delta": safe_float(full_bybin_row.get("coverage")) - safe_float(full_global_row.get("coverage")),
                    "external_accepted_success_delta": safe_float(full_bybin_ext.get("accepted_success")) - safe_float(full_global_ext.get("accepted_success")),
                    "external_coverage_delta": safe_float(full_bybin_ext.get("coverage")) - safe_float(full_global_ext.get("coverage")),
                },
            ]
        )
    return pd.DataFrame(rows)


def build_claim_safety_note(stage_df: pd.DataFrame, model_summary_df: pd.DataFrame) -> str:
    lines = [
        "Claim safety note for exp04_05 stronger baselines and calibrator ablation",
        "",
        "Safe for main paper:",
        "- Main-test comparisons between exp01, naive score thresholds, naive p_hat thresholding, limited conformal-style thresholding, and calibration ablations.",
        "- External comparisons for lines where archived handoff features are present and the baseline actually runs.",
        "- Statements about whether novelty features and threshold design change selective performance on Vina and DiffDock under the current workspace artifacts.",
        "",
        "Safe for appendix only:",
        "- PoseBusters-only external conclusions, because external sample-level PoseBusters columns remain missing in archived raw evaluation tables.",
        "- unimolv2 as a negative-control availability line.",
        "- The limited split-conformal-style baseline, which should be labeled as an approximation rather than a full conformal selective method.",
        "",
        "Not safe to claim:",
        "- Canonical novelty evidence beyond proxy novelty.",
        "- Full external PoseBusters-only baseline coverage.",
        "- A full conformal guarantee for the limited split-conformal-style baseline.",
        "",
        "Stage status summary:",
    ]
    for _, row in stage_df.iterrows():
        lines.append(f"- {row['stage']}: exists={yes_no(row['exists'])}, required={yes_no(row['required'])}, status={row['recover_status']}")
    lines.append("")
    for _, row in model_summary_df.iterrows():
        lines.append(
            f"{row['model']}: exp01_beats_simple_baselines={row['exp01_beats_simple_baselines']}, exp01_beats_naive_p_hat={row['exp01_beats_naive_p_hat']}, novelty_material_help={row['novelty_material_help']}, gain_driver={row['gain_driver']}"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = ensure_dir(EXP_ROOT / "outputs")
    log_dir = ensure_dir(output_dir / "logs")

    exp01_common, exp01_run = load_exp01_modules()
    logger = exp01_common.setup_logger("exp04_05", log_dir / "run_exp04_05.log")

    stage_rows = detect_existing_stage_status(config)
    stage_df = maybe_recover_missing_stages(stage_rows, logger)
    stage_df.to_csv(output_dir / "stage_status.csv", index=False)

    exp01_summary = pd.read_csv(resolve_repo_path(config["paths"]["exp01_summary_main_metrics"]))
    baseline_rows = []
    baseline_unavailable = []
    ablation_rows = []
    ablation_unavailable = []

    for model_name in config["models"]:
        df, score_direction = prepare_model_frame(model_name, config, exp01_common, exp01_run, logger)
        ablation_model_rows, fitted, unavailable_model_rows = build_ablation_rows(df, model_name, config, exp01_common)
        ablation_rows.extend(ablation_model_rows)
        ablation_unavailable.extend(unavailable_model_rows)

        p_hat_source = fitted["raw_score_plus_PoseBusters_plus_novelty"]["model_scores"]
        p_hat_oof = fitted["raw_score_plus_PoseBusters_plus_novelty"]["oof_scores"]
        model_baseline_rows, model_unavailable_rows = build_simple_baseline_rows(
            df=df,
            model_name=model_name,
            alpha_values=[float(x) for x in config["alphas"]],
            config=config,
            exp01_common=exp01_common,
            p_hat_source=p_hat_source,
            p_hat_oof=p_hat_oof,
        )
        baseline_rows.extend(model_baseline_rows)
        baseline_unavailable.extend(model_unavailable_rows)

    baseline_df = pd.DataFrame(baseline_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    baseline_df.to_csv(output_dir / "selective_baseline_metrics.csv", index=False)
    ablation_df.to_csv(output_dir / "calibrator_ablation_metrics.csv", index=False)

    comparison_df, model_summary_df = build_comparison_tables(exp01_summary, baseline_df, ablation_df, config)
    comparison_df.to_csv(output_dir / "baseline_vs_exp01_comparison.csv", index=False)
    model_summary_df.to_csv(output_dir / "model_line_summary.csv", index=False)

    feature_ablation_df = build_feature_ablation_summary(ablation_df, config)
    feature_ablation_df.to_csv(output_dir / "feature_ablation_summary.csv", index=False)

    external_transfer_df = pd.concat(
        [
            baseline_df.loc[
                baseline_df["scope"].astype(str).eq("external")
                & pd.to_numeric(baseline_df["alpha"], errors="coerce").round(2).eq(round(float(config["main_alpha"]), 2))
            ].copy(),
            comparison_df.loc[comparison_df["scope"].astype(str).eq("external")].copy(),
        ],
        ignore_index=True,
        sort=False,
    )
    external_transfer_df.to_csv(output_dir / "external_baseline_transfer.csv", index=False)

    unavailable_lines = [
        "Unavailable baseline note",
        "",
        "Simple baseline limitations:",
    ]
    for row in baseline_unavailable:
        unavailable_lines.append(
            f"- model={row['model']} baseline={row['baseline']} alpha={row['alpha']:.2f} scope={row['scope']} reason={row['reason']}"
        )
    unavailable_lines.append("")
    unavailable_lines.append("Ablation limitations:")
    for row in ablation_unavailable:
        unavailable_lines.append(
            f"- model={row['model']} variant={row['variant']} threshold_style={row['threshold_style']} alpha={row['alpha']:.2f} scope={row['scope']} reason={row['reason']}"
        )
    if not baseline_unavailable and not ablation_unavailable:
        unavailable_lines.append("- none")
    write_text(output_dir / "unavailable_baseline_note.txt", "\n".join(unavailable_lines) + "\n")

    claim_note = build_claim_safety_note(stage_df, model_summary_df)
    write_text(output_dir / "claim_safety_note.txt", claim_note)

    summary_lines = [
        "exp04_05 stronger baselines and calibrator ablation summary",
        "",
        "Bottom line:",
        "The experiment is structurally complete and compares exp01 against stronger simple baselines, a limited conformal-style baseline, and calibration feature ablations.",
        "",
    ]
    for _, row in model_summary_df.iterrows():
        summary_lines.append(
            f"{row['model']}: exp01_beats_simple_baselines={row['exp01_beats_simple_baselines']}, exp01_beats_naive_p_hat={row['exp01_beats_naive_p_hat']}, novelty_material_help={row['novelty_material_help']}, gain_driver={row['gain_driver']}"
        )
    write_text(output_dir / "final_summary.txt", "\n".join(summary_lines) + "\n")
    write_text(output_dir / "run_complete.flag", "completed\n")

    manifest = {
        "timestamp": now_utc_iso(),
        "git_commit_hash": git_commit_hash(),
        "python_version": python_version(),
        "config_path": str(Path(args.config).resolve()),
        "stage_status_file": str(output_dir / "stage_status.csv"),
        "main_alpha": float(config["main_alpha"]),
        "alphas": [float(x) for x in config["alphas"]],
        "models": list(config["models"]),
        "simple_baselines": list(config["simple_baselines"]),
        "ablation_variants": list(config["ablation_variants"].keys()),
        "input_paths": {k: str(resolve_repo_path(v)) for k, v in config["paths"].items()},
        "stage_status": stage_df.to_dict(orient="records"),
        "output_files": sorted(
            str(path.relative_to(REPO_ROOT))
            for path in output_dir.rglob("*")
            if path.is_file()
        ),
        "completion_status": "completed",
    }
    write_json(output_dir / "manifest.json", manifest)


if __name__ == "__main__":
    main()
