from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from common import (
    MissingInputEvent,
    align_score,
    as_numeric,
    compute_selective_metrics,
    ensure_dir,
    fit_oof_logistic,
    handoff_member_map,
    infer_score_direction,
    load_config,
    read_handoff_table,
    select_global_threshold,
    setup_logger,
    write_text,
)


PB_COLUMNS = [
    "posebusters_pass",
    "posebusters_violation_count",
    "posebusters_keyfail_count",
]

STRATUM_FLAGS = {
    "novel-pocket": "is_novel_pocket",
    "novel-protein": "is_novel_protein",
    "novel-ligand": "is_novel_ligand",
    "novel-all": "is_novel_all",
}


def canonicalize_raw_eval(raw_df: pd.DataFrame, model_name: str, logger) -> pd.DataFrame:
    cal_df = raw_df.loc[raw_df["dataset_name"].eq("PLINDER-CAL")].copy()
    cal_df["scope"] = "calibration"
    cal_df["subset_name"] = "validation"
    for flag_col in STRATUM_FLAGS.values():
        cal_df[flag_col] = 0

    test_df = raw_df.loc[raw_df["dataset_name"].astype(str).str.startswith("PLINDER-TEST")].copy()
    if test_df.empty:
        raise RuntimeError(f"Recovered raw evaluation table for {model_name} has no PLINDER test rows.")

    conflict_cols = [
        "top1_success",
        "raw_score_top1",
        "prediction_available",
        "posebusters_pass",
        "posebusters_violation_count",
        "posebusters_keyfail_count",
        "failure_reason",
    ]
    for column in conflict_cols:
        if column in test_df.columns:
            conflict_n = int(test_df.groupby("sample_id")[column].nunique(dropna=False).gt(1).sum())
            if conflict_n > 0:
                logger.warning(
                    "test_duplicate_conflict model=%s column=%s conflict_sample_ids=%s",
                    model_name,
                    column,
                    conflict_n,
                )

    pooled = test_df.sort_values(["sample_id", "dataset_name", "stratum"]).drop_duplicates("sample_id").copy()
    pooled["dataset_name"] = "PLINDER-TEST"
    pooled["stratum"] = "novel-pooled"
    pooled["scope"] = "main_test"
    pooled["subset_name"] = "novel-pooled"
    for stratum_name, flag_col in STRATUM_FLAGS.items():
        sample_ids = set(test_df.loc[test_df["stratum"].eq(stratum_name), "sample_id"].astype(str))
        pooled[flag_col] = pooled["sample_id"].astype(str).isin(sample_ids).astype(int)

    external_df = raw_df.loc[raw_df["dataset_name"].eq("POSEX-TEST")].copy()
    external_df["scope"] = "external"
    external_df["subset_name"] = external_df["stratum"].fillna("cross-docking")
    for flag_col in STRATUM_FLAGS.values():
        external_df[flag_col] = 0

    canonical = pd.concat([cal_df, pooled, external_df], ignore_index=True, sort=False)
    canonical["model"] = model_name
    return canonical


def merge_proxy_features(
    canonical_df: pd.DataFrame,
    proxy_df: pd.DataFrame,
    missing_label: str,
    logger,
    events: List[MissingInputEvent],
    model_name: str,
) -> pd.DataFrame:
    merge_cols = ["sample_id", "P_sim", "K_sim", "L_sim", "D_sim", "D_bin", "proxy_source", "reference_policy"]
    merged = canonical_df.merge(
        proxy_df[merge_cols].drop_duplicates("sample_id"),
        on="sample_id",
        how="left",
    )
    merged["D_bin"] = merged["D_bin"].fillna(missing_label)

    plinder_missing = merged[merged["scope"].isin(["calibration", "main_test"]) & merged["D_sim"].isna()]
    if not plinder_missing.empty:
        message = f"{model_name}: {len(plinder_missing)} PLINDER rows are missing D_sim after proxy merge."
        events.append(MissingInputEvent(category="warning", detail=message))
        logger.warning(message)

    external_missing = int(merged.loc[merged["scope"].eq("external"), "D_sim"].isna().sum())
    if external_missing > 0:
        message = f"{model_name}: {external_missing} external PoseX rows are missing the external novelty proxy after merge."
        events.append(MissingInputEvent(category="warning", detail=message))
        logger.warning(message)

    return merged


def build_feature_matrix(
    df: pd.DataFrame,
    calibration_mask: pd.Series,
    feature_cfg: Dict,
    logger,
    model_name: str,
    method_name: str,
) -> tuple[pd.DataFrame, pd.Series, List[str], Dict[str, float]]:
    features: Dict[str, pd.Series] = {}
    feature_names: List[str] = []
    applicability_parts: List[pd.Series] = []
    impute_values: Dict[str, float] = {}

    def add_numeric_feature(raw_name: str, series: pd.Series, add_missing_flag: bool = True) -> None:
        numeric = as_numeric(series)
        cal_numeric = numeric.loc[calibration_mask]
        non_null = cal_numeric.dropna()
        if non_null.empty:
            fill_value = 0.0
            logger.warning(
                "feature_imputation_default_zero model=%s method=%s feature=%s",
                model_name,
                method_name,
                raw_name,
            )
        else:
            fill_value = float(non_null.median())
        impute_values[raw_name] = fill_value
        features[raw_name] = numeric.fillna(fill_value).astype(float)
        feature_names.append(raw_name)
        if add_missing_flag:
            missing_name = f"{raw_name}_missing_flag"
            features[missing_name] = numeric.isna().astype(float)
            feature_names.append(missing_name)
        applicability_parts.append(numeric.notna())

    if feature_cfg.get("use_raw_score", False):
        add_numeric_feature("raw_score_aligned", df["raw_score_aligned"], add_missing_flag=True)
        features["score_missing_flag"] = df["raw_score_aligned"].isna().astype(float)
        if "score_missing_flag" not in feature_names:
            feature_names.append("score_missing_flag")

    if feature_cfg.get("use_posebusters", False):
        for column in PB_COLUMNS:
            add_numeric_feature(column, df[column], add_missing_flag=True)

    if feature_cfg.get("use_d_sim", False):
        add_numeric_feature("D_sim", df["D_sim"], add_missing_flag=True)

    if feature_cfg.get("use_similarity_triplet", False):
        for column in ["P_sim", "K_sim", "L_sim"]:
            add_numeric_feature(column, df[column], add_missing_flag=True)

    if not feature_names:
        raise RuntimeError(f"Method {method_name} has an empty feature set.")

    X_all = pd.DataFrame(features, index=df.index)
    applicability = pd.Series(False, index=df.index, dtype=bool)
    for part in applicability_parts:
        applicability = applicability | part.fillna(False).astype(bool)
    return X_all, applicability, feature_names, impute_values


def fit_method_scores(
    df: pd.DataFrame,
    method_name: str,
    method_cfg: Dict,
    calibration_cfg: Dict,
    success_column: str,
    logger,
    events: List[MissingInputEvent],
) -> tuple[pd.Series, pd.Series, Dict]:
    calibration_mask = df["scope"].eq("calibration")
    X_all, applicability, feature_names, impute_values = build_feature_matrix(
        df=df,
        calibration_mask=calibration_mask,
        feature_cfg=method_cfg["feature_set"],
        logger=logger,
        model_name=str(df["model"].iloc[0]),
        method_name=method_name,
    )

    applicability_mode = "observed_feature_rows"
    applicable_calibration_n = int(applicability.loc[calibration_mask].sum())
    if applicable_calibration_n == 0:
        applicability = pd.Series(True, index=df.index, dtype=bool)
        applicability_mode = "missing_only_fallback_all_rows"
        detail = (
            f"{df['model'].iloc[0]}/{method_name}: calibration had no rows with observed base features; "
            "falling back to all-row applicability so the missingness-only feature set can still be calibrated."
        )
        events.append(MissingInputEvent(category="warning", detail=detail))
        logger.warning(detail)

    y_cal = as_numeric(df.loc[calibration_mask, success_column]).fillna(0).astype(int)
    X_cal = X_all.loc[calibration_mask]
    fit_status = "ok"

    try:
        oof_scores, fitted_model = fit_oof_logistic(
            X=X_cal,
            y=y_cal,
            cv_folds=int(calibration_cfg["cv_folds"]),
            random_state=int(calibration_cfg["random_state"]),
            max_iter=int(calibration_cfg["max_iter"]),
            class_weight=calibration_cfg.get("class_weight"),
        )
        model_scores = pd.Series(fitted_model.predict_proba(X_all)[:, 1], index=df.index, dtype=float)
    except Exception as exc:
        fit_status = f"constant_fallback:{exc}"
        fallback_score = float(y_cal.mean()) if len(y_cal) > 0 else 0.0
        oof_scores = pd.Series(fallback_score, index=X_cal.index, dtype=float)
        model_scores = pd.Series(fallback_score, index=df.index, dtype=float)
        detail = f"{df['model'].iloc[0]}/{method_name}: calibrator fell back to a constant predictor because {exc}"
        events.append(MissingInputEvent(category="warning", detail=detail))
        logger.warning(detail)

    model_scores = model_scores.where(applicability, np.nan)
    oof_scores = oof_scores.where(applicability.loc[calibration_mask], np.nan)
    metadata = {
        "fit_status": fit_status,
        "feature_names": feature_names,
        "impute_values": impute_values,
        "applicable_rows": int(model_scores.notna().sum()),
        "applicable_calibration_rows": int(oof_scores.notna().sum()),
        "applicability_mode": applicability_mode,
    }
    return model_scores, oof_scores, metadata


def select_thresholds_for_method(
    calibration_scores: pd.Series,
    calibration_labels: pd.Series,
    calibration_bins: pd.Series,
    alpha: float,
    method_name: str,
    model_name: str,
    threshold_mode: str,
    min_bin_calibration_n: int,
    logger,
) -> tuple[float, Dict[str, float], List[Dict]]:
    global_stats = select_global_threshold(calibration_scores, calibration_labels, alpha)
    global_threshold = float(global_stats["threshold"])
    threshold_rows: List[Dict] = [
        {
            "model": model_name,
            "method": method_name,
            "alpha": float(alpha),
            "threshold_mode": "global",
            "bin_label": "ALL",
            "threshold": global_threshold,
            "n_calibration_rows": int(global_stats["n_calibration_rows"]),
            "calibration_coverage": float(global_stats["coverage"]),
            "calibration_accepted_risk": float(global_stats["accepted_risk"]) if pd.notna(global_stats["accepted_risk"]) else np.nan,
            "calibration_accepted_success": float(global_stats["accepted_success"]) if pd.notna(global_stats["accepted_success"]) else np.nan,
            "selection_status": global_stats.get("fallback_reason", "") or "ok",
            "selection_note": "global_threshold",
        }
    ]

    bin_thresholds: Dict[str, float] = {}
    if threshold_mode != "by_bin":
        return global_threshold, bin_thresholds, threshold_rows

    unique_bins = sorted(str(x) for x in calibration_bins.fillna("MISSING").astype(str).unique())
    for bin_label in unique_bins:
        bin_mask = calibration_bins.fillna("MISSING").astype(str).eq(bin_label)
        available_n = int((bin_mask & calibration_scores.notna() & calibration_labels.notna()).sum())
        if available_n < int(min_bin_calibration_n):
            bin_thresholds[bin_label] = global_threshold
            threshold_rows.append(
                {
                    "model": model_name,
                    "method": method_name,
                    "alpha": float(alpha),
                    "threshold_mode": "by_bin",
                    "bin_label": bin_label,
                    "threshold": global_threshold,
                    "n_calibration_rows": available_n,
                    "calibration_coverage": np.nan,
                    "calibration_accepted_risk": np.nan,
                    "calibration_accepted_success": np.nan,
                    "selection_status": "global_fallback",
                    "selection_note": f"insufficient_bin_calibration_rows:{available_n}",
                }
            )
            logger.warning(
                "threshold_bin_fallback model=%s method=%s alpha=%s bin=%s available_n=%s",
                model_name,
                method_name,
                alpha,
                bin_label,
                available_n,
            )
            continue

        bin_stats = select_global_threshold(
            calibration_scores.loc[bin_mask],
            calibration_labels.loc[bin_mask],
            alpha,
        )
        selection_status = bin_stats.get("fallback_reason", "") or "ok"
        threshold_value = float(bin_stats["threshold"])
        bin_thresholds[bin_label] = threshold_value
        threshold_rows.append(
            {
                "model": model_name,
                "method": method_name,
                "alpha": float(alpha),
                "threshold_mode": "by_bin",
                "bin_label": bin_label,
                "threshold": threshold_value,
                "n_calibration_rows": int(bin_stats["n_calibration_rows"]),
                "calibration_coverage": float(bin_stats["coverage"]),
                "calibration_accepted_risk": float(bin_stats["accepted_risk"]) if pd.notna(bin_stats["accepted_risk"]) else np.nan,
                "calibration_accepted_success": float(bin_stats["accepted_success"]) if pd.notna(bin_stats["accepted_success"]) else np.nan,
                "selection_status": selection_status,
                "selection_note": "bin_specific_threshold",
            }
        )
    return global_threshold, bin_thresholds, threshold_rows


def apply_thresholds(
    scores: pd.Series,
    bin_labels: pd.Series,
    threshold_mode: str,
    global_threshold: float,
    bin_thresholds: Dict[str, float],
    fallback_to_global: bool,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    accepted = pd.Series(False, index=scores.index, dtype=bool)
    applied_threshold = pd.Series(np.nan, index=scores.index, dtype=float)
    threshold_source = pd.Series("", index=scores.index, dtype=object)

    for idx in scores.index:
        score = scores.loc[idx]
        current_bin = str(bin_labels.loc[idx]) if pd.notna(bin_labels.loc[idx]) else "MISSING"
        if threshold_mode == "global":
            threshold_value = global_threshold
            source = "global"
        else:
            if current_bin in bin_thresholds:
                threshold_value = bin_thresholds[current_bin]
                source = f"bin:{current_bin}"
            elif fallback_to_global:
                threshold_value = global_threshold
                source = f"global_fallback:{current_bin}"
            else:
                threshold_value = float("inf")
                source = f"reject_unknown_bin:{current_bin}"
        applied_threshold.loc[idx] = float(threshold_value)
        threshold_source.loc[idx] = source
        accepted.loc[idx] = bool(pd.notna(score) and float(score) >= float(threshold_value))

    return accepted, applied_threshold, threshold_source


def metric_row(
    subset: pd.DataFrame,
    accepted: pd.Series,
    model_name: str,
    method_name: str,
    alpha: float,
    scope: str,
    dataset_name: str,
    subset_name: str,
    threshold_mode: str,
    fit_status: str,
    applicability_mode: str,
) -> Dict:
    metrics = compute_selective_metrics(subset["top1_success"], accepted)
    return {
        "model": model_name,
        "method": method_name,
        "alpha": float(alpha),
        "scope": scope,
        "dataset_name": dataset_name,
        "subset_name": subset_name,
        "threshold_mode": threshold_mode,
        "fit_status": fit_status,
        "applicability_mode": applicability_mode,
        "p_hat_nonnull_n": int(subset["method_score"].notna().sum()),
        **metrics,
    }


def make_method_comparison(summary_main: pd.DataFrame, analysis_alpha: float) -> pd.DataFrame:
    pooled = summary_main.loc[
        summary_main["alpha"].astype(float).round(10).eq(float(analysis_alpha))
        & summary_main["subset_name"].isin(["validation", "novel-pooled", "cross-docking"])
    ].copy()
    base = pooled.loc[
        pooled["method"].eq("global_base"),
        ["model", "scope", "subset_name", "coverage", "accepted_risk", "accepted_success"],
    ].rename(
        columns={
            "coverage": "base_coverage",
            "accepted_risk": "base_accepted_risk",
            "accepted_success": "base_accepted_success",
        }
    )
    comparison = pooled.merge(base, on=["model", "scope", "subset_name"], how="left")
    comparison["delta_coverage_vs_global_base"] = comparison["coverage"] - comparison["base_coverage"]
    comparison["delta_accepted_risk_vs_global_base"] = comparison["accepted_risk"] - comparison["base_accepted_risk"]
    comparison["delta_accepted_success_vs_global_base"] = comparison["accepted_success"] - comparison["base_accepted_success"]
    return comparison.sort_values(["model", "scope", "subset_name", "method"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run novelty-aware risk control experiment for EXP01.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    log_dir = ensure_dir(output_dir / "logs")
    logger = setup_logger("exp01_run_experiment", log_dir / "run_experiment_internal.log")

    config = load_config(args.config)
    members = handoff_member_map()
    paths = config["paths"]
    model_order = list(config["model_order"])
    method_cfgs = config["method_configs"]
    success_column = config["evaluation"]["success_column"]
    raw_score_column = config["evaluation"]["raw_score_column"]
    include_external = bool(config["evaluation"].get("include_external_split", True))
    external_fallback = bool(config["evaluation"].get("external_bin_fallback_to_global", True))
    missing_label = str(config["binning"]["missing_label"])
    min_bin_n = int(config["binning"]["min_bin_calibration_n"])
    analysis_alpha = float(config["analysis_alpha"])

    handoff_tar = Path(paths["handoff_tar"])
    if not handoff_tar.is_absolute():
        handoff_tar = Path.cwd() / handoff_tar
    if not handoff_tar.exists():
        raise FileNotFoundError(f"Missing recovered handoff archive: {handoff_tar}")

    proxy_path = output_dir / "local_plinder_novelty_proxy.csv"
    if not proxy_path.exists():
        raise FileNotFoundError(f"Missing novelty proxy table: {proxy_path}")
    proxy_df = pd.read_csv(proxy_path)

    summary_main_rows: List[Dict] = []
    summary_bin_rows: List[Dict] = []
    threshold_rows: List[Dict] = []
    events: List[MissingInputEvent] = []

    if not proxy_df.loc[proxy_df["scope"].eq("external") & proxy_df["D_sim"].notna()].empty:
        events.append(
            MissingInputEvent(
                category="warning",
                detail="PoseX external novelty uses a group-level qtm proxy that is analogous to, but not identical with, PLINDER D_sim.",
            )
        )

    for model_name in model_order:
        raw_member = members[f"raw_eval_{model_name}"]
        raw_df = read_handoff_table(handoff_tar, raw_member)
        canonical_df = canonicalize_raw_eval(raw_df, model_name=model_name, logger=logger)
        canonical_df = merge_proxy_features(
            canonical_df=canonical_df,
            proxy_df=proxy_df,
            missing_label=missing_label,
            logger=logger,
            events=events,
            model_name=model_name,
        )

        direction = infer_score_direction(
            canonical_df.loc[canonical_df["scope"].eq("calibration"), raw_score_column],
            canonical_df.loc[canonical_df["scope"].eq("calibration"), success_column],
        )
        canonical_df["raw_score_aligned"] = align_score(canonical_df[raw_score_column], direction)
        logger.info("score_direction model=%s direction=%s", model_name, direction)

        for method_name, method_cfg in method_cfgs.items():
            method_scores, oof_scores, fit_meta = fit_method_scores(
                df=canonical_df,
                method_name=method_name,
                method_cfg=method_cfg,
                calibration_cfg=config["calibration"],
                success_column=success_column,
                logger=logger,
                events=events,
            )

            method_df = canonical_df.copy()
            method_df["method_score"] = method_scores
            method_df["method_oof_score"] = np.nan
            method_df.loc[method_df["scope"].eq("calibration"), "method_oof_score"] = oof_scores.values

            calibration_mask = method_df["scope"].eq("calibration")
            calibration_labels = as_numeric(method_df.loc[calibration_mask, success_column]).fillna(0).astype(int)
            calibration_scores = method_df.loc[calibration_mask, "method_oof_score"]
            calibration_bins = method_df.loc[calibration_mask, "D_bin"].fillna(missing_label)

            for alpha in config["alphas"]:
                global_threshold, bin_thresholds, threshold_info = select_thresholds_for_method(
                    calibration_scores=calibration_scores,
                    calibration_labels=calibration_labels,
                    calibration_bins=calibration_bins,
                    alpha=float(alpha),
                    method_name=method_name,
                    model_name=model_name,
                    threshold_mode=method_cfg["threshold_mode"],
                    min_bin_calibration_n=min_bin_n,
                    logger=logger,
                )
                for row in threshold_info:
                    row["score_direction"] = direction
                    row["fit_status"] = fit_meta["fit_status"]
                    row["feature_names"] = "|".join(fit_meta["feature_names"])
                    row["applicability_mode"] = fit_meta["applicability_mode"]
                    threshold_rows.append(row)

                accepted, applied_threshold, threshold_source = apply_thresholds(
                    scores=method_df["method_score"],
                    bin_labels=method_df["D_bin"],
                    threshold_mode=method_cfg["threshold_mode"],
                    global_threshold=global_threshold,
                    bin_thresholds=bin_thresholds,
                    fallback_to_global=external_fallback,
                )
                method_df["accepted"] = accepted
                method_df["applied_threshold"] = applied_threshold
                method_df["threshold_source"] = threshold_source

                pooled_scopes = [
                    ("calibration", "PLINDER-CAL", "validation"),
                    ("main_test", "PLINDER-TEST", "novel-pooled"),
                ]
                if include_external:
                    pooled_scopes.append(("external", "POSEX-TEST", "cross-docking"))

                for scope, dataset_name, subset_name in pooled_scopes:
                    subset = method_df.loc[method_df["scope"].eq(scope)].copy()
                    if subset.empty:
                        continue
                    summary_main_rows.append(
                        metric_row(
                            subset=subset,
                            accepted=subset["accepted"],
                            model_name=model_name,
                            method_name=method_name,
                            alpha=float(alpha),
                            scope=scope,
                            dataset_name=dataset_name,
                            subset_name=subset_name,
                            threshold_mode=method_cfg["threshold_mode"],
                            fit_status=fit_meta["fit_status"],
                            applicability_mode=fit_meta["applicability_mode"],
                        )
                    )

                test_subset = method_df.loc[method_df["scope"].eq("main_test")].copy()
                for subset_name, flag_col in STRATUM_FLAGS.items():
                    subset = test_subset.loc[test_subset[flag_col].eq(1)].copy()
                    if subset.empty:
                        continue
                    summary_main_rows.append(
                        metric_row(
                            subset=subset,
                            accepted=subset["accepted"],
                            model_name=model_name,
                            method_name=method_name,
                            alpha=float(alpha),
                            scope="main_test_stratum",
                            dataset_name="PLINDER-TEST",
                            subset_name=subset_name,
                            threshold_mode=method_cfg["threshold_mode"],
                            fit_status=fit_meta["fit_status"],
                            applicability_mode=fit_meta["applicability_mode"],
                        )
                    )

                for scope in ["calibration", "main_test"] + (["external"] if include_external else []):
                    scoped = method_df.loc[method_df["scope"].eq(scope)].copy()
                    if scoped.empty:
                        continue
                    for bin_label, subset in scoped.groupby("D_bin", dropna=False):
                        row = metric_row(
                            subset=subset,
                            accepted=subset["accepted"],
                            model_name=model_name,
                            method_name=method_name,
                            alpha=float(alpha),
                            scope=scope,
                            dataset_name=str(subset["dataset_name"].iloc[0]),
                            subset_name=str(subset["subset_name"].iloc[0]),
                            threshold_mode=method_cfg["threshold_mode"],
                            fit_status=fit_meta["fit_status"],
                            applicability_mode=fit_meta["applicability_mode"],
                        )
                        row["D_bin"] = str(bin_label)
                        summary_bin_rows.append(row)

    summary_main = pd.DataFrame(summary_main_rows)
    summary_bins = pd.DataFrame(summary_bin_rows)
    summary_thresholds = pd.DataFrame(threshold_rows)

    if summary_main.empty:
        raise RuntimeError("No summary metrics were produced for EXP01.")

    summary_main = summary_main.sort_values(["model", "method", "alpha", "scope", "subset_name"]).reset_index(drop=True)
    summary_bins = summary_bins.sort_values(["model", "method", "alpha", "scope", "D_bin"]).reset_index(drop=True)
    summary_thresholds = summary_thresholds.sort_values(["model", "method", "alpha", "threshold_mode", "bin_label"]).reset_index(drop=True)
    method_comparison = make_method_comparison(summary_main, analysis_alpha=analysis_alpha)

    summary_main.to_csv(output_dir / "summary_main_metrics.csv", index=False)
    summary_bins.to_csv(output_dir / "summary_novelty_bin_metrics.csv", index=False)
    summary_thresholds.to_csv(output_dir / "summary_thresholds.csv", index=False)
    method_comparison.to_csv(output_dir / "method_comparison.csv", index=False)

    if events:
        missing_text = "\n".join(event.to_line() for event in events)
    else:
        missing_text = "warning: none"
    write_text(output_dir / "missing_input_report.txt", missing_text + "\n")
    logger.info("wrote_experiment_outputs output_dir=%s", output_dir)


if __name__ == "__main__":
    main()
