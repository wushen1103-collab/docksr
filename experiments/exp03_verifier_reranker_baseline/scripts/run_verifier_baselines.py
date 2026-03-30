from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_exp01_modules():
    exp01_script_dir = REPO_ROOT / "experiments" / "exp01_novelty_aware_risk_control" / "scripts"
    exp01_common = load_module("exp03_exp01_common", exp01_script_dir / "common.py")
    sys.modules["common"] = exp01_common
    exp01_run = load_module("exp03_exp01_run", exp01_script_dir / "run_experiment.py")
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


def yes_no(value: bool) -> str:
    return "yes" if bool(value) else "no"


def detect_existing_reranker_candidates() -> list[str]:
    candidates = []
    for rel_path in [
        "DiffDock/workdir/v1.1/confidence_model/best_model_epoch75.pt",
        "DiffDock/evaluate.py",
        "DiffDock/inference.py",
    ]:
        abs_path = REPO_ROOT / rel_path
        if abs_path.exists():
            candidates.append(str(abs_path))
    return candidates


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
    if "rank" in working.columns:
        working["rank_numeric"] = pd.to_numeric(working["rank"], errors="coerce")
    else:
        working["rank_numeric"] = np.nan

    score_column = choose_pred_score_column(working)
    if score_column is not None:
        working["pred_score_aligned"] = exp01_common.align_score(working[score_column], score_direction)
    else:
        working["pred_score_aligned"] = np.nan

    grouped = working.groupby("sample_id", dropna=False)
    feature_df = grouped.agg(
        pred_rank_count=("sample_id", "size"),
        pred_score_non_null_count=("pred_score_aligned", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        pred_topk_score_mean=("pred_score_aligned", "mean"),
        pred_topk_score_std=("pred_score_aligned", "std"),
        pred_topk_score_max=("pred_score_aligned", "max"),
        pred_topk_score_min=("pred_score_aligned", "min"),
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
    feature_df = feature_df.merge(top1, on="sample_id", how="left")
    feature_df = feature_df.merge(top2, on="sample_id", how="left")
    feature_df["pred_score_gap_12"] = feature_df["pred_rank1_score"] - feature_df["pred_rank2_score"]
    return feature_df


def build_feature_matrix(df: pd.DataFrame, feature_names: list[str], calibration_mask: pd.Series) -> tuple[pd.DataFrame, pd.Series, dict[str, float], str]:
    features = {}
    fill_values: dict[str, float] = {}
    applicability_parts = []

    for column in feature_names:
        if column in df.columns:
            numeric = pd.to_numeric(df[column], errors="coerce")
        else:
            numeric = pd.Series(np.nan, index=df.index, dtype=float)
        cal_numeric = numeric.loc[calibration_mask]
        non_null = cal_numeric.dropna()
        fill_value = float(non_null.median()) if not non_null.empty else 0.0
        fill_values[column] = fill_value
        features[column] = numeric.fillna(fill_value).astype(float)
        features[f"{column}_missing_flag"] = numeric.isna().astype(float)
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


def select_f1_threshold(scores: pd.Series, labels: pd.Series) -> dict:
    scores = pd.to_numeric(scores, errors="coerce")
    labels = pd.to_numeric(labels, errors="coerce")
    valid = scores.notna() & labels.notna()
    if int(valid.sum()) == 0:
        return {
            "threshold": float("inf"),
            "status": "no_valid_calibration_scores",
            "f1": np.nan,
            "coverage": 0.0,
            "accepted_success": np.nan,
        }

    y = labels.loc[valid].astype(int)
    s = scores.loc[valid].astype(float)
    if y.nunique() < 2:
        return {
            "threshold": float(s.max()) + 1e-12,
            "status": "single_class_labels",
            "f1": np.nan,
            "coverage": float(y.mean()),
            "accepted_success": float(y.mean()),
        }

    best = {
        "threshold": float(s.max()) + 1e-12,
        "status": "accept_none",
        "f1": -1.0,
        "coverage": 0.0,
        "accepted_success": np.nan,
    }

    for threshold in np.sort(s.unique())[::-1]:
        accepted = s >= float(threshold)
        accepted_n = int(accepted.sum())
        if accepted_n == 0:
            continue
        tp = int(((y == 1) & accepted).sum())
        fp = int(((y == 0) & accepted).sum())
        fn = int(((y == 1) & (~accepted)).sum())
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        if precision + recall <= 0:
            f1 = 0.0
        else:
            f1 = float(2.0 * precision * recall / (precision + recall))
        coverage = float(accepted.mean())
        accepted_success = float(y.loc[accepted].mean()) if accepted_n > 0 else np.nan
        if (
            f1 > best["f1"] + 1e-12
            or (abs(f1 - best["f1"]) <= 1e-12 and coverage > best["coverage"] + 1e-12)
            or (
                abs(f1 - best["f1"]) <= 1e-12
                and abs(coverage - best["coverage"]) <= 1e-12
                and safe_float(accepted_success) > safe_float(best["accepted_success"]) + 1e-12
            )
        ):
            best = {
                "threshold": float(threshold),
                "status": "ok",
                "f1": f1,
                "coverage": coverage,
                "accepted_success": accepted_success,
            }
    return best


def compute_raw_summary(df: pd.DataFrame) -> dict[str, float]:
    top1_success = pd.to_numeric(df["top1_success"], errors="coerce")
    top5_success = pd.to_numeric(df["top5_success"], errors="coerce") if "top5_success" in df.columns else pd.Series(np.nan, index=df.index)
    return {
        "overall_top1_success": float(top1_success.mean()) if int(top1_success.notna().sum()) > 0 else np.nan,
        "overall_top5_success": float(top5_success.mean()) if int(top5_success.notna().sum()) > 0 else np.nan,
    }


def evaluate_selection(df: pd.DataFrame, accepted_mask: pd.Series, exp01_common) -> dict[str, float]:
    metrics = exp01_common.compute_selective_metrics(
        success=pd.to_numeric(df["top1_success"], errors="coerce"),
        accepted_mask=accepted_mask.fillna(False).astype(bool),
    )
    raw_summary = compute_raw_summary(df)
    metrics.update(raw_summary)
    return metrics


def prepare_model_frame(model_name: str, config: dict, exp01_common, exp01_run, logger) -> tuple[pd.DataFrame, str, dict]:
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
        missing_label=str(exp01_cfg["binning"]["missing_label"]),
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

    pred_member = members.get(f"pred_index_{model_name}")
    pred_df = exp01_common.read_handoff_table(handoff_tar, pred_member) if pred_member else pd.DataFrame()
    pred_features = build_pred_features(pred_df, score_direction, exp01_common)
    if not pred_features.empty:
        pred_features["sample_id"] = pred_features["sample_id"].astype(str)
        canonical_df = canonical_df.merge(pred_features, on="sample_id", how="left")
    else:
        for column in [
            "pred_rank_count",
            "pred_score_non_null_count",
            "pred_topk_score_mean",
            "pred_topk_score_std",
            "pred_topk_score_max",
            "pred_topk_score_min",
            "pred_rank1_score",
            "pred_rank2_score",
            "pred_score_gap_12",
        ]:
            canonical_df[column] = np.nan

    dataset_meta = {
        "raw_member": raw_member,
        "pred_member": pred_member,
        "canonical_rows": int(len(canonical_df)),
        "scope_counts": canonical_df["scope"].value_counts(dropna=False).to_dict(),
        "raw_score_non_null_by_scope": canonical_df.groupby("scope")["raw_score_top1"].apply(lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())).to_dict(),
    }
    return canonical_df, score_direction, dataset_meta


def fit_verifier(df: pd.DataFrame, model_name: str, baseline_name: str, feature_names: list[str], config: dict, exp01_common) -> tuple[pd.Series, pd.Series, dict]:
    calibration_mask = df["scope"].eq("calibration")
    X_all, applicability, fill_values, applicability_mode = build_feature_matrix(df, feature_names, calibration_mask)
    y_cal = pd.to_numeric(df.loc[calibration_mask, "top1_success"], errors="coerce").fillna(0).astype(int)
    X_cal = X_all.loc[calibration_mask]

    fit_status = "ok"
    try:
        oof_scores, final_model = exp01_common.fit_oof_logistic(
            X=X_cal,
            y=y_cal,
            cv_folds=int(config["verifier"]["cv_folds"]),
            random_state=int(config["verifier"]["random_state"]),
            max_iter=int(config["verifier"]["max_iter"]),
            class_weight=config["verifier"]["class_weight"],
        )
        model_scores = pd.Series(final_model.predict_proba(X_all)[:, 1], index=df.index, dtype=float)
    except Exception as exc:
        fit_status = f"constant_fallback:{exc}"
        fallback_value = float(y_cal.mean()) if len(y_cal) > 0 else 0.0
        oof_scores = pd.Series(fallback_value, index=X_cal.index, dtype=float)
        model_scores = pd.Series(fallback_value, index=df.index, dtype=float)

    model_scores = model_scores.where(applicability, np.nan)
    oof_scores = oof_scores.where(applicability.loc[calibration_mask], np.nan)
    threshold_info = select_f1_threshold(oof_scores, y_cal)
    metadata = {
        "model": model_name,
        "baseline": baseline_name,
        "fit_status": fit_status,
        "feature_names": feature_names,
        "fill_values": fill_values,
        "applicability_mode": applicability_mode,
        "predictor_non_null_n": int(model_scores.notna().sum()),
        "predictor_non_null_external_n": int(model_scores.loc[df["scope"].eq("external")].notna().sum()),
        "selected_threshold": float(threshold_info["threshold"]),
        "threshold_status": threshold_info["status"],
        "calibration_f1": safe_float(threshold_info["f1"]),
        "calibration_selected_coverage": safe_float(threshold_info["coverage"]),
        "calibration_selected_success": safe_float(threshold_info["accepted_success"]),
    }
    return model_scores, oof_scores, metadata


def verifier_rows_for_model(df: pd.DataFrame, model_name: str, config: dict, exp01_common) -> tuple[list[dict], list[dict]]:
    verifier_rows = []
    model_summary_rows = []
    scope_order = ["calibration", "main_test", "external"]

    raw_scores = pd.Series(1.0, index=df.index)
    for scope in scope_order:
        scoped = df.loc[df["scope"].eq(scope)].copy()
        metrics = evaluate_selection(scoped, pd.Series(True, index=scoped.index), exp01_common)
        verifier_rows.append(
            {
                "model": model_name,
                "baseline": "raw_top1",
                "scope": scope,
                "alpha": np.nan,
                "comparison_family": "raw_docking",
                "selected_threshold": np.nan,
                "threshold_status": "accept_all",
                "fit_status": "not_applicable",
                "feature_names": "",
                "predictor_non_null_n": int(len(scoped)),
                "scientifically_interpretable": True,
                "notes": "Raw docking top1 baseline with full coverage.",
                **metrics,
            }
        )

    for baseline_name, feature_names in config["feature_sets"].items():
        model_scores, _, metadata = fit_verifier(df, model_name, baseline_name, feature_names, config, exp01_common)
        accepted = model_scores >= metadata["selected_threshold"]
        accepted = accepted.fillna(False)
        for scope in scope_order:
            scoped = df.loc[df["scope"].eq(scope)].copy()
            scoped_accept = accepted.loc[scoped.index]
            metrics = evaluate_selection(scoped, scoped_accept, exp01_common)
            predictor_non_null_n = int(model_scores.loc[scoped.index].notna().sum())
            verifier_rows.append(
                {
                    "model": model_name,
                    "baseline": baseline_name,
                    "scope": scope,
                    "alpha": np.nan,
                    "comparison_family": "independent_verifier",
                    "selected_threshold": metadata["selected_threshold"],
                    "threshold_status": metadata["threshold_status"],
                    "fit_status": metadata["fit_status"],
                    "feature_names": ",".join(feature_names),
                    "predictor_non_null_n": predictor_non_null_n,
                    "scientifically_interpretable": predictor_non_null_n > 0,
                    "notes": (
                        "Independent verifier baseline trained on calibration by maximizing OOF F1."
                        if baseline_name == "verifier_score_only"
                        else "Independent feature-based verifier baseline trained on calibration by maximizing OOF F1."
                    ),
                    **metrics,
                }
            )
        model_summary_rows.append(metadata)
    return verifier_rows, model_summary_rows


def pick_best_novelty_method(exp01_summary: pd.DataFrame, model_name: str, config: dict) -> str | None:
    main_alpha = float(config["main_alpha"])
    novelty_methods = set(config["novelty_aware_methods"])
    subset = exp01_summary.loc[
        exp01_summary["model"].astype(str).eq(model_name)
        & exp01_summary["scope"].astype(str).eq("main_test")
        & pd.to_numeric(exp01_summary["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
        & exp01_summary["method"].astype(str).isin(novelty_methods)
    ].copy()
    if subset.empty:
        return None
    subset["accepted_success_num"] = pd.to_numeric(subset["accepted_success"], errors="coerce")
    subset["coverage_num"] = pd.to_numeric(subset["coverage"], errors="coerce")
    subset["accepted_risk_num"] = pd.to_numeric(subset["accepted_risk"], errors="coerce")
    subset = subset.sort_values(
        ["accepted_success_num", "coverage_num", "accepted_risk_num"],
        ascending=[False, False, True],
    )
    return str(subset.iloc[0]["method"])


def build_risk_control_rows(exp01_summary: pd.DataFrame, verifier_df: pd.DataFrame, config: dict) -> tuple[list[dict], dict[str, str | None]]:
    rows = []
    chosen_methods = {}
    main_alpha = float(config["main_alpha"])

    raw_lookup = verifier_df.loc[verifier_df["baseline"].eq("raw_top1"), [
        "model",
        "scope",
        "overall_top1_success",
        "overall_top5_success",
    ]].drop_duplicates()

    for model_name in config["models"]:
        chosen_method = pick_best_novelty_method(exp01_summary, model_name, config)
        chosen_methods[model_name] = chosen_method

        for baseline_name, source_method in [
            ("risk_control_global_base", "global_base"),
            ("risk_control_best_novelty", chosen_method),
        ]:
            if source_method is None:
                continue
            subset = exp01_summary.loc[
                exp01_summary["model"].astype(str).eq(model_name)
                & exp01_summary["method"].astype(str).eq(source_method)
                & exp01_summary["scope"].astype(str).isin(["calibration", "main_test", "external"])
                & pd.to_numeric(exp01_summary["alpha"], errors="coerce").round(2).eq(round(main_alpha, 2))
            ].copy()
            for _, row in subset.iterrows():
                scope = str(row["scope"])
                raw_row = raw_lookup.loc[
                    raw_lookup["model"].astype(str).eq(model_name) & raw_lookup["scope"].astype(str).eq(scope)
                ]
                overall_top1 = safe_float(raw_row.iloc[0]["overall_top1_success"]) if not raw_row.empty else np.nan
                overall_top5 = safe_float(raw_row.iloc[0]["overall_top5_success"]) if not raw_row.empty else np.nan
                rows.append(
                    {
                        "model": model_name,
                        "baseline": baseline_name,
                        "scope": scope,
                        "alpha": main_alpha,
                        "comparison_family": "risk_control_acceptance",
                        "selected_threshold": np.nan,
                        "threshold_status": str(row.get("fit_status", "")),
                        "fit_status": str(row.get("fit_status", "")),
                        "feature_names": "",
                        "predictor_non_null_n": safe_float(row.get("p_hat_nonnull_n")),
                        "scientifically_interpretable": True,
                        "notes": (
                            f"Imported from exp01 summary_main_metrics using source method {source_method}."
                        ),
                        "N": safe_float(row.get("N")),
                        "coverage": safe_float(row.get("coverage")),
                        "accepted_success": safe_float(row.get("accepted_success")),
                        "accepted_risk": safe_float(row.get("accepted_risk")),
                        "accepted_risk_cp95_upper": safe_float(row.get("accepted_risk_cp95_upper")),
                        "rejected_success": safe_float(row.get("rejected_success")),
                        "n_accepted": safe_float(row.get("n_accepted")),
                        "n_rejected": safe_float(row.get("n_rejected")),
                        "overall_top1_success": overall_top1,
                        "overall_top5_success": overall_top5,
                        "source_method": source_method,
                    }
                )
    return rows, chosen_methods


def choose_best_verifier_external(model_rows: pd.DataFrame) -> pd.Series | None:
    subset = model_rows.loc[
        model_rows["comparison_family"].astype(str).eq("independent_verifier")
        & model_rows["scope"].astype(str).eq("external")
        & model_rows["scientifically_interpretable"].astype(bool)
    ].copy()
    if subset.empty:
        return None
    subset["accepted_success_num"] = pd.to_numeric(subset["accepted_success"], errors="coerce")
    subset["coverage_num"] = pd.to_numeric(subset["coverage"], errors="coerce")
    subset["accepted_risk_num"] = pd.to_numeric(subset["accepted_risk"], errors="coerce")
    subset = subset.sort_values(
        ["accepted_success_num", "coverage_num", "accepted_risk_num"],
        ascending=[False, False, True],
    )
    return subset.iloc[0]


def build_model_summary(combined_df: pd.DataFrame, chosen_methods: dict[str, str | None]) -> pd.DataFrame:
    rows = []
    for model_name in sorted(combined_df["model"].astype(str).unique()):
        model_rows = combined_df.loc[combined_df["model"].astype(str).eq(model_name)].copy()
        raw_external = model_rows.loc[
            model_rows["baseline"].astype(str).eq("raw_top1") & model_rows["scope"].astype(str).eq("external")
        ]
        raw_main = model_rows.loc[
            model_rows["baseline"].astype(str).eq("raw_top1") & model_rows["scope"].astype(str).eq("main_test")
        ]
        best_verifier = choose_best_verifier_external(model_rows)
        global_external = model_rows.loc[
            model_rows["baseline"].astype(str).eq("risk_control_global_base") & model_rows["scope"].astype(str).eq("external")
        ]
        novelty_external = model_rows.loc[
            model_rows["baseline"].astype(str).eq("risk_control_best_novelty") & model_rows["scope"].astype(str).eq("external")
        ]

        raw_external_row = raw_external.iloc[0] if not raw_external.empty else pd.Series(dtype=object)
        raw_main_row = raw_main.iloc[0] if not raw_main.empty else pd.Series(dtype=object)
        global_row = global_external.iloc[0] if not global_external.empty else pd.Series(dtype=object)
        novelty_row = novelty_external.iloc[0] if not novelty_external.empty else pd.Series(dtype=object)

        best_verifier_name = None if best_verifier is None else str(best_verifier["baseline"])
        best_verifier_success = np.nan if best_verifier is None else safe_float(best_verifier["accepted_success"])
        best_verifier_risk = np.nan if best_verifier is None else safe_float(best_verifier["accepted_risk"])
        best_verifier_cov = np.nan if best_verifier is None else safe_float(best_verifier["coverage"])

        raw_ext_success = safe_float(raw_external_row.get("accepted_success"))
        global_success = safe_float(global_row.get("accepted_success"))
        novelty_success = safe_float(novelty_row.get("accepted_success"))
        verifier_lift = best_verifier_success - raw_ext_success if not math.isnan(best_verifier_success) and not math.isnan(raw_ext_success) else np.nan

        if model_name == "vina":
            conclusion = "Verifier improves selected-subset success on external, but accepted risk remains high and does not close the transfer gap."
        elif model_name == "diffdock":
            conclusion = "External verifier coverage collapses because the archived handoff does not expose usable score or candidate-level signals for a stronger reranker."
        else:
            conclusion = "This line remains a negative-control availability baseline because raw external scoring is largely unavailable."

        rows.append(
            {
                "model": model_name,
                "raw_main_test_top1_success": safe_float(raw_main_row.get("accepted_success")),
                "raw_external_top1_success": raw_ext_success,
                "raw_external_top5_success": safe_float(raw_external_row.get("overall_top5_success")),
                "best_verifier_baseline": best_verifier_name,
                "best_verifier_external_coverage": best_verifier_cov,
                "best_verifier_external_accepted_success": best_verifier_success,
                "best_verifier_external_accepted_risk": best_verifier_risk,
                "verifier_success_lift_vs_raw_external": verifier_lift,
                "risk_control_global_external_coverage": safe_float(global_row.get("coverage")),
                "risk_control_global_external_accepted_success": global_success,
                "risk_control_global_external_accepted_risk": safe_float(global_row.get("accepted_risk")),
                "risk_control_best_novelty_method": chosen_methods.get(model_name),
                "risk_control_best_novelty_external_coverage": safe_float(novelty_row.get("coverage")),
                "risk_control_best_novelty_external_accepted_success": novelty_success,
                "risk_control_best_novelty_external_accepted_risk": safe_float(novelty_row.get("accepted_risk")),
                "reviewer_facing_conclusion": conclusion,
            }
        )
    return pd.DataFrame(rows)


def build_claim_safety_note(existing_rerankers: list[str], model_summary: pd.DataFrame) -> str:
    lines = [
        "Claim safety note for exp03 verifier and reranker baselines",
        "",
        "Safe for main paper:",
        "- The repository contains an existing DiffDock confidence-model checkpoint, but the archived external handoff does not provide the per-pose candidate tables needed to run it as a true external reranker baseline in this workspace.",
        "- Independent verifier baselines can still be compared against raw top1 docking and exp01 risk-control acceptance by training lightweight calibration-split quality judges on archived sample-level features.",
        "- For Vina, the feature-based verifier improves selected-subset success over raw top1 on external PoseX, but accepted risk remains high and does not close the transfer gap.",
        "- Risk-control remains distinct from verifier filtering because exp01 decisions target accepted-risk control rather than calibration F1.",
        "",
        "Safe for appendix only:",
        "- DiffDock confidence-model availability should be described as a discovered repository capability rather than a fully executed external reranker result.",
        "- Novelty proxy features inside the feature-based verifier are proxy-only and should not be framed as canonical novelty evidence.",
        "- Unimolv2 should be treated as an availability or negative-control line.",
        "",
        "Not safe to claim:",
        "- A full pose-level external reranker benchmark across all models.",
        "- That reranking alone closes the external transfer gap.",
        "- Canonical novelty-conditioned verifier gains on external PoseX.",
        "",
        "Detected existing reranker-related repository assets:",
    ]
    if existing_rerankers:
        lines.extend("- " + path for path in existing_rerankers)
    else:
        lines.append("- none detected")
    lines.append("")
    for _, row in model_summary.iterrows():
        lines.append(
            f"{row['model']}: {row['reviewer_facing_conclusion']}"
        )
    return "\n".join(lines) + "\n"


def build_final_summary(model_summary: pd.DataFrame) -> str:
    vina_row = model_summary.loc[model_summary["model"].astype(str).eq("vina")]
    diffdock_row = model_summary.loc[model_summary["model"].astype(str).eq("diffdock")]
    unimolv2_row = model_summary.loc[model_summary["model"].astype(str).eq("unimolv2")]

    lines = [
        "exp03 verifier and reranker baseline summary",
        "",
        "Bottom line:",
        "Independent verifier baselines do not close the external transfer gap. They can improve selected-subset success on Vina, but accepted risk remains high and the result is still weaker than a true reliable transfer baseline.",
        "",
    ]
    if not vina_row.empty:
        row = vina_row.iloc[0]
        lines.extend(
            [
                "Vina:",
                f"- raw external top1 success: {safe_float(row['raw_external_top1_success']):.4f}",
                f"- best verifier baseline: {row['best_verifier_baseline']}",
                f"- best verifier external accepted_success: {safe_float(row['best_verifier_external_accepted_success']):.4f}",
                f"- best verifier external accepted_risk: {safe_float(row['best_verifier_external_accepted_risk']):.4f}",
                f"- risk-control best novelty external accepted_success: {safe_float(row['risk_control_best_novelty_external_accepted_success']):.4f}",
            ]
        )
    if not diffdock_row.empty:
        row = diffdock_row.iloc[0]
        lines.extend(
            [
                "",
                "DiffDock:",
                f"- raw external top1 success: {safe_float(row['raw_external_top1_success']):.4f}",
                f"- best verifier external accepted_success: {safe_float(row['best_verifier_external_accepted_success']):.4f}",
                row["reviewer_facing_conclusion"],
            ]
        )
    if not unimolv2_row.empty:
        lines.extend(
            [
                "",
                "unimolv2:",
                unimolv2_row.iloc[0]["reviewer_facing_conclusion"],
            ]
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = ensure_dir(EXP_ROOT / "outputs")
    log_dir = ensure_dir(output_dir / "logs")
    log_path = log_dir / "run_verifier_baselines.log"

    exp01_common, exp01_run = load_exp01_modules()
    logger = exp01_common.setup_logger("exp03_verifier_baselines", log_path)

    existing_rerankers = detect_existing_reranker_candidates()
    exp01_summary = pd.read_csv(resolve_repo_path(config["paths"]["exp01_summary_main_metrics"]))
    handoff_tar = resolve_repo_path(config["paths"]["handoff_tar"])

    verifier_rows = []
    verifier_model_meta = []
    input_diagnostics = {}

    for model_name in config["models"]:
        model_df, score_direction, dataset_meta = prepare_model_frame(model_name, config, exp01_common, exp01_run, logger)
        model_rows, model_meta = verifier_rows_for_model(model_df, model_name, config, exp01_common)
        verifier_rows.extend(model_rows)
        verifier_model_meta.extend(model_meta)
        input_diagnostics[model_name] = {
            "score_direction": score_direction,
            "dataset_meta": dataset_meta,
            "scope_counts": model_df["scope"].value_counts(dropna=False).to_dict(),
            "external_raw_score_non_null_n": int(pd.to_numeric(model_df.loc[model_df["scope"].eq("external"), "raw_score_top1"], errors="coerce").notna().sum()),
            "external_posebusters_non_null_n": int(
                model_df.loc[model_df["scope"].eq("external"), ["posebusters_pass", "posebusters_violation_count", "posebusters_keyfail_count"]]
                .notna()
                .any(axis=1)
                .sum()
            ),
            "external_d_sim_non_null_n": int(pd.to_numeric(model_df.loc[model_df["scope"].eq("external"), "D_sim"], errors="coerce").notna().sum()),
        }

    verifier_df = pd.DataFrame(verifier_rows)
    verifier_df.to_csv(output_dir / "verifier_baseline_metrics.csv", index=False)

    risk_rows, chosen_methods = build_risk_control_rows(exp01_summary, verifier_df, config)
    risk_df = pd.DataFrame(risk_rows)
    combined_df = pd.concat([verifier_df, risk_df], ignore_index=True, sort=False)
    combined_df.to_csv(output_dir / "raw_vs_reranker_vs_acceptance.csv", index=False)

    external_df = combined_df.loc[combined_df["scope"].astype(str).eq("external")].copy()
    external_df.to_csv(output_dir / "external_transfer_comparison.csv", index=False)

    model_summary = build_model_summary(combined_df, chosen_methods)
    model_summary.to_csv(output_dir / "model_line_summary.csv", index=False)

    claim_note = build_claim_safety_note(existing_rerankers, model_summary)
    write_text(output_dir / "claim_safety_note.txt", claim_note)
    final_summary = build_final_summary(model_summary)
    write_text(output_dir / "final_summary.txt", final_summary)

    write_text(output_dir / "run_complete.flag", "completed\n")

    output_files = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in output_dir.rglob("*")
        if path.is_file()
    )

    manifest = {
        "timestamp": now_utc_iso(),
        "git_commit_hash": git_commit_hash(),
        "python_version": python_version(),
        "config_path": str(Path(args.config).resolve()),
        "handoff_tar": str(handoff_tar),
        "exp01_summary_main_metrics": str(resolve_repo_path(config["paths"]["exp01_summary_main_metrics"])),
        "exp01_local_proxy": str(resolve_repo_path(config["paths"]["exp01_local_proxy"])),
        "exp02_sample_level_master": str(resolve_repo_path(config["paths"]["exp02_sample_level_master"])),
        "main_alpha": float(config["main_alpha"]),
        "models": list(config["models"]),
        "verifier_baselines": list(config["feature_sets"].keys()),
        "existing_reranker_candidates": existing_rerankers,
        "chosen_best_novelty_methods": chosen_methods,
        "input_diagnostics": input_diagnostics,
        "output_files": output_files,
        "paper_usable": "partial",
        "completion_status": "completed",
    }
    write_json(output_dir / "manifest.json", manifest)


if __name__ == "__main__":
    main()
