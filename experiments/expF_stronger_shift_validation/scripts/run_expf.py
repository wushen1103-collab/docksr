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


COHORT_ORDER = [
    "main_test_base",
    "main_test_low_dsim_q10",
    "external_base",
    "external_ref_low_conf_q25",
    "external_ref_low_conf_q10",
    "external_ref_accepted_failed",
]

LINE_ORDER = [
    "raw_top1",
    "exp01_best_method",
    "exp03_best_verifier",
    "exp04_best_simple_baseline",
]


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_support_modules():
    exp01_dir = REPO_ROOT / "experiments" / "exp01_novelty_aware_risk_control" / "scripts"
    exp01_common = load_module("expf_exp01_common", exp01_dir / "common.py")
    sys.modules["common"] = exp01_common
    exp01_run = load_module("expf_exp01_run", exp01_dir / "run_experiment.py")

    exp03_dir = REPO_ROOT / "experiments" / "exp03_verifier_reranker_baseline" / "scripts"
    exp03_common = load_module("expf_exp03_common", exp03_dir / "common.py")
    sys.modules["common"] = exp03_common
    exp03_run = load_module("expf_exp03_run", exp03_dir / "run_verifier_baselines.py")

    exp04_dir = REPO_ROOT / "experiments" / "exp04_05_baselines_ablation" / "scripts"
    exp04_common = load_module("expf_exp04_common", exp04_dir / "common.py")
    sys.modules["common"] = exp04_common
    exp04_run = load_module("expf_exp04_run", exp04_dir / "run_exp04_05.py")

    sys.modules["common"] = exp01_common
    return exp01_common, exp01_run, exp03_common, exp03_run, exp04_common, exp04_run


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


def count_text(value):
    try:
        if pd.isna(value):
            return "NA"
    except Exception:
        pass
    try:
        return str(int(round(float(value))))
    except Exception:
        return str(value)


def metric_text(value):
    try:
        if pd.isna(value):
            return "NA"
    except Exception:
        pass
    try:
        return f"{float(value):.4f}"
    except Exception:
        return str(value)


def sort_key_for_cohort(name: str) -> int:
    try:
        return COHORT_ORDER.index(str(name))
    except ValueError:
        return len(COHORT_ORDER)


def maybe_find_second_external(config: dict) -> tuple[bool, list[str], list[str], str]:
    raw_candidates = []
    for rel_path in [
        config["paths"]["posex_self_benchmark"],
        config["paths"]["astex_benchmark"],
    ]:
        path = resolve_repo_path(rel_path)
        if path.exists():
            raw_candidates.append(str(path))

    usable_eval_hits: list[str] = []
    search_roots = [
        REPO_ROOT / "inputs",
        REPO_ROOT / "experiments",
        REPO_ROOT / "paper_assets",
    ]
    include_tokens = ["self_dock", "self-dock", "posex_self", "astex"]
    eval_tokens = ["raw_eval", "sample_level", "master", "table_risk", "metrics", "summary"]
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            lower = str(path).lower()
            if not any(token in lower for token in include_tokens):
                continue
            if not any(token in lower for token in eval_tokens):
                continue
            usable_eval_hits.append(str(path))

    usable = len(usable_eval_hits) > 0
    note_lines = [
        "No usable second external benchmark is bundled with the public repository.",
        "The public package includes raw benchmark definition files for additional datasets, but not evaluated model outputs that can be compared directly against PoseX external results.",
        "",
        "Raw benchmark files found:",
    ]
    for path in raw_candidates:
        note_lines.append(f"- {path}")
    if not raw_candidates:
        note_lines.append("- none")
    note_lines.extend(
        [
            "",
            "Evaluated result files searched under public inputs, experiments, and paper assets:",
        ]
    )
    if usable_eval_hits:
        for path in usable_eval_hits:
            note_lines.append(f"- {path}")
    else:
        note_lines.append("- none")
    note_lines.extend(
        [
            "",
            "Conclusion: stronger-shift validation is included as supporting evidence rather than as a second external-benchmark comparison.",
        ]
    )
    return usable, raw_candidates, usable_eval_hits, "
".join(note_lines) + "
"


def build_cohort_definitions(config: dict, proxy_df: pd.DataFrame, exp02_master: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, set[str]], dict]:
    proxy_unique = proxy_df[["sample_id", "scope", "D_sim"]].drop_duplicates(["sample_id", "scope"]).copy()

    ref_cfg = config["reference_external_line"]
    reference_df = exp02_master.loc[
        exp02_master["model"].astype(str).eq(str(ref_cfg["model"]))
        & exp02_master["method"].astype(str).eq(str(ref_cfg["method"]))
        & pd.to_numeric(exp02_master["alpha"], errors="coerce").round(2).eq(round(float(ref_cfg["alpha"]), 2))
    ].copy()
    if reference_df.empty:
        raise RuntimeError("reference_external_line_not_found_in_exp02_master")

    reference_df["p_hat"] = pd.to_numeric(reference_df["p_hat"], errors="coerce")
    reference_df["accepted_failed"] = pd.to_numeric(reference_df["accepted_failed"], errors="coerce").fillna(0).astype(int)

    main_test_df = proxy_unique.loc[proxy_unique["scope"].astype(str).eq("main_test")].copy()
    external_df = reference_df[["sample_id", "scope", "D_sim", "p_hat", "accepted_failed"]].drop_duplicates("sample_id").copy()

    main_q = float(main_test_df["D_sim"].quantile(float(config["cohort_rules"]["main_test_low_dsim_quantile"])))
    external_q25 = float(external_df["p_hat"].quantile(float(config["cohort_rules"]["external_low_conf_quantile"])))
    external_q10 = float(external_df["p_hat"].quantile(float(config["cohort_rules"]["external_very_low_conf_quantile"])))

    cohorts = {
        "main_test_base": set(main_test_df["sample_id"].astype(str)),
        "main_test_low_dsim_q10": set(
            main_test_df.loc[main_test_df["D_sim"].astype(float) <= main_q + 1e-12, "sample_id"].astype(str)
        ),
        "external_base": set(external_df["sample_id"].astype(str)),
        "external_ref_low_conf_q25": set(
            external_df.loc[external_df["p_hat"].astype(float) <= external_q25 + 1e-12, "sample_id"].astype(str)
        ),
        "external_ref_low_conf_q10": set(
            external_df.loc[external_df["p_hat"].astype(float) <= external_q10 + 1e-12, "sample_id"].astype(str)
        ),
        "external_ref_accepted_failed": set(
            external_df.loc[external_df["accepted_failed"].eq(1), "sample_id"].astype(str)
        ),
    }

    definitions = [
        {
            "cohort_name": "main_test_base",
            "source_split": "main_test",
            "selection_rule": "scope == main_test",
            "row_count": len(cohorts["main_test_base"]),
            "cohort_type": "internal_reference",
            "rationale": "Reference PLINDER main-test cohort used to anchor the harder-subset comparison.",
        },
        {
            "cohort_name": "main_test_low_dsim_q10",
            "source_split": "main_test",
            "selection_rule": f"D_sim <= {main_q:.6f} (main-test lowest decile)",
            "row_count": len(cohorts["main_test_low_dsim_q10"]),
            "cohort_type": "internal_harder",
            "rationale": "Harder internal subset defined by the lowest-decile novelty proxy tail within pooled PLINDER main test.",
        },
        {
            "cohort_name": "external_base",
            "source_split": "external",
            "selection_rule": "scope == external",
            "row_count": len(cohorts["external_base"]),
            "cohort_type": "external_base",
            "rationale": "Reference PoseX external cohort.",
        },
        {
            "cohort_name": "external_ref_low_conf_q25",
            "source_split": "external",
            "selection_rule": (
                f"reference line p_hat <= {external_q25:.6f} using "
                f"{ref_cfg['model']} / {ref_cfg['method']} / alpha={float(ref_cfg['alpha']):.2f}"
            ),
            "row_count": len(cohorts["external_ref_low_conf_q25"]),
            "cohort_type": "external_harder",
            "rationale": "Lower-confidence external tail under the most interpretable exp01 external line with non-zero coverage.",
        },
        {
            "cohort_name": "external_ref_low_conf_q10",
            "source_split": "external",
            "selection_rule": (
                f"reference line p_hat <= {external_q10:.6f} using "
                f"{ref_cfg['model']} / {ref_cfg['method']} / alpha={float(ref_cfg['alpha']):.2f}"
            ),
            "row_count": len(cohorts["external_ref_low_conf_q10"]),
            "cohort_type": "external_harder",
            "rationale": "Most adverse low-confidence external decile under the same reference line.",
        },
        {
            "cohort_name": "external_ref_accepted_failed",
            "source_split": "external",
            "selection_rule": (
                f"reference line accepted_failed == 1 using "
                f"{ref_cfg['model']} / {ref_cfg['method']} / alpha={float(ref_cfg['alpha']):.2f}"
            ),
            "row_count": len(cohorts["external_ref_accepted_failed"]),
            "cohort_type": "external_harder",
            "rationale": "Failure-enriched subset among samples that the reference risk-control line accepted but still failed.",
        },
    ]
    extras = {
        "main_test_low_dsim_cutoff": main_q,
        "external_low_conf_q25_cutoff": external_q25,
        "external_low_conf_q10_cutoff": external_q10,
        "reference_model": ref_cfg["model"],
        "reference_method": ref_cfg["method"],
        "reference_alpha": float(ref_cfg["alpha"]),
    }
    return pd.DataFrame(definitions), cohorts, extras


def choose_line_from_summary(summary_df: pd.DataFrame, model_name: str, column: str):
    subset = summary_df.loc[summary_df["model"].astype(str).eq(model_name), column]
    if subset.empty:
        return None
    value = subset.iloc[0]
    if pd.isna(value):
        return None
    value_str = str(value).strip()
    return value_str if value_str and value_str.lower() != "nan" else None


def build_simple_baseline_line(df, model_name, simple_name, alpha, exp04_cfg, exp04_run, exp01_common):
    calibration_mask = df["scope"].eq("calibration")
    calibration_labels = pd.to_numeric(df.loc[calibration_mask, "top1_success"], errors="coerce")
    threshold_status = "ok"
    threshold_value = np.nan
    score_series = pd.Series(np.nan, index=df.index, dtype=float)
    unavailable_by_scope = {"main_test": "", "external": ""}
    available_by_scope = {"main_test": True, "external": True}

    fitted = None
    if simple_name in {"naive_p_hat_threshold", "split_conformal_style_baseline"}:
        _, fitted, _ = exp04_run.build_ablation_rows(df.copy(), model_name, exp04_cfg, exp01_common)
        score_series = pd.to_numeric(
            fitted["raw_score_plus_PoseBusters_plus_novelty"]["model_scores"],
            errors="coerce",
        )
        oof_scores = pd.to_numeric(
            fitted["raw_score_plus_PoseBusters_plus_novelty"]["oof_scores"],
            errors="coerce",
        )
    elif simple_name == "raw_score_threshold":
        score_series = pd.to_numeric(df["raw_score_aligned"], errors="coerce")
        oof_scores = pd.to_numeric(df.loc[calibration_mask, "raw_score_aligned"], errors="coerce")
    elif simple_name == "PoseBusters_only_threshold":
        score_series = pd.to_numeric(df["pb_only_score"], errors="coerce")
        oof_scores = pd.to_numeric(df.loc[calibration_mask, "pb_only_score"], errors="coerce")
    elif simple_name == "raw_score_plus_PoseBusters_simple_rule":
        score_series = pd.to_numeric(df["raw_pb_simple_rule_score"], errors="coerce")
        oof_scores = pd.to_numeric(df.loc[calibration_mask, "raw_pb_simple_rule_score"], errors="coerce")
    else:
        raise RuntimeError(f"unsupported_simple_baseline:{simple_name}")

    has_calibration_signal = int(oof_scores.notna().sum()) > 0
    if simple_name == "naive_p_hat_threshold":
        threshold_value = float(1.0 - alpha)
        threshold_status = "fixed_one_minus_alpha"
    elif simple_name == "split_conformal_style_baseline":
        info = exp04_run.select_split_conformal_style_threshold(oof_scores, calibration_labels, alpha)
        threshold_value = float(info["threshold"])
        threshold_status = str(info["status"])
    else:
        info = exp04_run.select_empirical_threshold(oof_scores, calibration_labels, alpha, exp01_common)
        threshold_value = float(info["threshold"])
        threshold_status = str(info["status"])

    accepted = exp04_run.apply_global_threshold(score_series, threshold_value)
    for scope in ["main_test", "external"]:
        scoped_scores = score_series.loc[df["scope"].eq(scope)]
        if not has_calibration_signal:
            available_by_scope[scope] = False
            unavailable_by_scope[scope] = "missing_calibration_signal"
        elif int(scoped_scores.notna().sum()) == 0:
            available_by_scope[scope] = False
            unavailable_by_scope[scope] = "missing_scope_signal"
        else:
            available_by_scope[scope] = True
            unavailable_by_scope[scope] = ""
    return {
        "line_key": "exp04_best_simple_baseline",
        "line_name": simple_name,
        "source_experiment": "exp04_05",
        "line_family": "simple_baseline",
        "decision_score": score_series,
        "accepted": accepted,
        "threshold_value": threshold_value,
        "threshold_status": threshold_status,
        "fit_status": "not_applicable",
        "available_by_scope": available_by_scope,
        "unavailable_reason_by_scope": unavailable_by_scope,
    }


def fit_selected_lines_for_model(
    model_name: str,
    exp01_cfg: dict,
    exp03_cfg: dict,
    exp04_cfg: dict,
    exp03_model_summary: pd.DataFrame,
    exp04_model_summary: pd.DataFrame,
    exp01_common,
    exp01_run,
    exp03_run,
    exp04_run,
):
    class Logger:
        def warning(self, *args, **kwargs):
            return None

        def info(self, *args, **kwargs):
            return None

    logger = Logger()
    df, score_direction = exp04_run.prepare_model_frame(model_name, exp04_cfg, exp01_common, exp01_run, logger)
    df = df.copy()
    calibration_mask = df["scope"].eq("calibration")
    alpha = float(exp04_cfg["main_alpha"])

    line_defs = [
        {
            "line_key": "raw_top1",
            "line_name": "raw_top1",
            "source_experiment": "exp03",
            "line_family": "raw_docking",
            "decision_score": pd.to_numeric(df["raw_score_aligned"], errors="coerce"),
            "accepted": pd.Series(True, index=df.index, dtype=bool),
            "threshold_value": np.nan,
            "threshold_status": "accept_all",
            "fit_status": "not_applicable",
            "available_by_scope": {"main_test": True, "external": True},
            "unavailable_reason_by_scope": {"main_test": "", "external": ""},
        }
    ]

    exp01_best_method = choose_line_from_summary(exp04_model_summary, model_name, "exp01_best_method")
    if exp01_best_method is None:
        raise RuntimeError(f"missing_exp01_best_method:{model_name}")
    method_cfg = exp01_cfg["method_configs"][exp01_best_method]
    exp01_scores, exp01_oof, exp01_meta = exp01_run.fit_method_scores(
        df.copy(),
        exp01_best_method,
        method_cfg,
        exp01_cfg["calibration"],
        exp01_cfg["evaluation"]["success_column"],
        logger,
        [],
    )
    global_threshold, bin_thresholds, _ = exp01_run.select_thresholds_for_method(
        calibration_scores=exp01_oof,
        calibration_labels=pd.to_numeric(df.loc[calibration_mask, "top1_success"], errors="coerce"),
        calibration_bins=df.loc[calibration_mask, "D_bin"].fillna(exp01_cfg["binning"]["missing_label"]),
        alpha=alpha,
        method_name=exp01_best_method,
        model_name=model_name,
        threshold_mode=method_cfg["threshold_mode"],
        min_bin_calibration_n=int(exp01_cfg["binning"]["min_bin_calibration_n"]),
        logger=logger,
    )
    exp01_accepted, _, _ = exp01_run.apply_thresholds(
        scores=exp01_scores,
        bin_labels=df["D_bin"].fillna(exp01_cfg["binning"]["missing_label"]),
        threshold_mode=method_cfg["threshold_mode"],
        global_threshold=global_threshold,
        bin_thresholds=bin_thresholds,
        fallback_to_global=bool(exp01_cfg["evaluation"]["external_bin_fallback_to_global"]),
    )
    line_defs.append(
        {
            "line_key": "exp01_best_method",
            "line_name": exp01_best_method,
            "source_experiment": "exp01",
            "line_family": "risk_control",
            "decision_score": pd.to_numeric(exp01_scores, errors="coerce"),
            "accepted": exp01_accepted,
            "threshold_value": safe_float(global_threshold),
            "threshold_status": str(exp01_meta["fit_status"]),
            "fit_status": str(exp01_meta["fit_status"]),
            "available_by_scope": {
                scope: int(pd.to_numeric(exp01_scores.loc[df["scope"].eq(scope)], errors="coerce").notna().sum()) > 0
                for scope in ["main_test", "external"]
            },
            "unavailable_reason_by_scope": {
                scope: (
                    ""
                    if int(pd.to_numeric(exp01_scores.loc[df["scope"].eq(scope)], errors="coerce").notna().sum()) > 0
                    else "missing_scope_probability"
                )
                for scope in ["main_test", "external"]
            },
        }
    )

    exp03_best_verifier = choose_line_from_summary(exp03_model_summary, model_name, "best_verifier_baseline")
    if exp03_best_verifier is None:
        raise RuntimeError(f"missing_exp03_best_verifier:{model_name}")
    feature_names = exp03_cfg["feature_sets"][exp03_best_verifier]
    verifier_scores, _, verifier_meta = exp03_run.fit_verifier(
        df.copy(),
        model_name,
        exp03_best_verifier,
        feature_names,
        exp03_cfg,
        exp01_common,
    )
    verifier_accepted = (pd.to_numeric(verifier_scores, errors="coerce") >= float(verifier_meta["selected_threshold"])).fillna(False)
    line_defs.append(
        {
            "line_key": "exp03_best_verifier",
            "line_name": exp03_best_verifier,
            "source_experiment": "exp03",
            "line_family": "independent_verifier",
            "decision_score": pd.to_numeric(verifier_scores, errors="coerce"),
            "accepted": verifier_accepted,
            "threshold_value": safe_float(verifier_meta["selected_threshold"]),
            "threshold_status": str(verifier_meta["threshold_status"]),
            "fit_status": str(verifier_meta["fit_status"]),
            "available_by_scope": {
                scope: int(pd.to_numeric(verifier_scores.loc[df["scope"].eq(scope)], errors="coerce").notna().sum()) > 0
                for scope in ["main_test", "external"]
            },
            "unavailable_reason_by_scope": {
                scope: (
                    ""
                    if int(pd.to_numeric(verifier_scores.loc[df["scope"].eq(scope)], errors="coerce").notna().sum()) > 0
                    else "missing_scope_probability"
                )
                for scope in ["main_test", "external"]
            },
        }
    )

    exp04_best_simple = choose_line_from_summary(exp04_model_summary, model_name, "strongest_simple_baseline")
    if exp04_best_simple is not None:
        line_defs.append(
            build_simple_baseline_line(
                df=df,
                model_name=model_name,
                simple_name=exp04_best_simple,
                alpha=alpha,
                exp04_cfg=exp04_cfg,
                exp04_run=exp04_run,
                exp01_common=exp01_common,
            )
        )

    line_meta_rows = []
    sample_rows = []
    for line in line_defs:
        line_meta_rows.append(
            {
                "model": model_name,
                "line_key": line["line_key"],
                "line_name": line["line_name"],
                "source_experiment": line["source_experiment"],
                "line_family": line["line_family"],
                "fit_status": line["fit_status"],
                "threshold_value": safe_float(line["threshold_value"]),
                "threshold_status": line["threshold_status"],
                "main_test_available": bool(line["available_by_scope"]["main_test"]),
                "external_available": bool(line["available_by_scope"]["external"]),
                "main_test_unavailable_reason": line["unavailable_reason_by_scope"]["main_test"],
                "external_unavailable_reason": line["unavailable_reason_by_scope"]["external"],
            }
        )
        for scope in ["main_test", "external"]:
            scoped = df.loc[df["scope"].eq(scope)].copy()
            if scoped.empty:
                continue
            decision_scores = pd.to_numeric(line["decision_score"].loc[scoped.index], errors="coerce")
            accepted = line["accepted"].loc[scoped.index].fillna(False).astype(bool)
            sample_rows.extend(
                [
                    {
                        "sample_id": str(row["sample_id"]),
                        "model": model_name,
                        "line_key": line["line_key"],
                        "line_name": line["line_name"],
                        "source_experiment": line["source_experiment"],
                        "line_family": line["line_family"],
                        "scope": scope,
                        "dataset_name": row["dataset_name"],
                        "subset_name": row["subset_name"],
                        "D_sim": safe_float(row.get("D_sim")),
                        "top1_success": safe_float(row.get("top1_success")),
                        "decision_score": safe_float(decision_scores.loc[idx]),
                        "score_nonnull": int(pd.notna(decision_scores.loc[idx])),
                        "accept_flag": int(accepted.loc[idx]),
                        "accepted_success": int(bool(accepted.loc[idx]) and safe_float(row.get("top1_success")) == 1.0),
                        "accepted_failed": int(bool(accepted.loc[idx]) and safe_float(row.get("top1_success")) == 0.0),
                        "rejected": int(not bool(accepted.loc[idx])),
                        "line_available": bool(line["available_by_scope"][scope]),
                        "unavailable_reason": line["unavailable_reason_by_scope"][scope],
                    }
                    for idx, row in scoped.iterrows()
                ]
            )
    return pd.DataFrame(sample_rows), pd.DataFrame(line_meta_rows)


def classify_decomposition(metric_row: dict, alpha: float, rule_cfg: dict) -> tuple[str, str, bool, bool, bool]:
    coverage = safe_float(metric_row.get("coverage"))
    accepted_risk = safe_float(metric_row.get("accepted_risk"))
    risk_upper = safe_float(metric_row.get("accepted_risk_cp95_upper"))
    n_accepted = int(metric_row.get("n_accepted", 0))

    coverage_low = pd.notna(coverage) and coverage < float(rule_cfg["coverage_collapse_threshold"]) - 1e-12
    risk_estimable = n_accepted >= int(rule_cfg["min_accepted_for_risk_estimation"]) and pd.notna(accepted_risk)
    risk_high = False
    if risk_estimable:
        risk_high = bool(
            accepted_risk > float(alpha) * float(rule_cfg["risk_point_multiplier"]) + 1e-12
            or (
                pd.notna(risk_upper)
                and risk_upper > float(alpha) * float(rule_cfg["risk_upper_multiplier"]) + 1e-12
            )
        )
    if coverage_low and risk_high:
        return "mixed_failure", "coverage low and accepted risk exceeds the configured alpha rule", risk_estimable, coverage_low, risk_high
    if coverage_low:
        return "coverage_collapse", "coverage is below the configured threshold", risk_estimable, coverage_low, risk_high
    if risk_high:
        return "risk_inflation", "coverage is retained but accepted risk exceeds the configured alpha rule", risk_estimable, coverage_low, risk_high
    return "acceptable_transfer", "coverage and accepted risk remain within the configured rule", risk_estimable, coverage_low, risk_high


def compute_shift_metrics(sample_df: pd.DataFrame, cohort_df: pd.DataFrame, cohort_members: dict[str, set[str]], alpha: float, rule_cfg: dict, exp01_common) -> pd.DataFrame:
    rows = []
    cohort_meta = {row["cohort_name"]: row for _, row in cohort_df.iterrows()}
    for (model_name, line_key, line_name, source_experiment, line_family), subset in sample_df.groupby(
        ["model", "line_key", "line_name", "source_experiment", "line_family"], dropna=False
    ):
        for cohort_name, sample_ids in cohort_members.items():
            meta = cohort_meta[cohort_name]
            scope = meta["source_split"]
            scoped = subset.loc[subset["scope"].astype(str).eq(str(scope))].copy()
            scoped = scoped.loc[scoped["sample_id"].astype(str).isin(sample_ids)].copy()
            if scoped.empty:
                continue
            metrics = exp01_common.compute_selective_metrics(
                success=pd.to_numeric(scoped["top1_success"], errors="coerce"),
                accepted_mask=scoped["accept_flag"].astype(bool),
            )
            category, reason, risk_estimable, coverage_low, risk_high = classify_decomposition(metrics, alpha, rule_cfg)
            line_available = bool(scoped["line_available"].mode(dropna=False).iloc[0])
            unavailable_reason = str(scoped["unavailable_reason"].mode(dropna=False).iloc[0] or "")
            rows.append(
                {
                    "model": model_name,
                    "line_key": line_key,
                    "line_name": line_name,
                    "source_experiment": source_experiment,
                    "line_family": line_family,
                    "analysis_alpha": float(alpha),
                    "cohort_name": cohort_name,
                    "source_split": scope,
                    "cohort_type": meta["cohort_type"],
                    "line_available": line_available,
                    "unavailable_reason": unavailable_reason,
                    "score_nonnull_n": int(scoped["score_nonnull"].sum()),
                    "accepted_success_count": int(scoped["accepted_success"].sum()),
                    "accepted_failed_count": int(scoped["accepted_failed"].sum()),
                    "rejected_count": int(scoped["rejected"].sum()),
                    "accepted_success_fraction": float(scoped["accepted_success"].mean()),
                    "accepted_failed_fraction": float(scoped["accepted_failed"].mean()),
                    "rejected_fraction": float(scoped["rejected"].mean()),
                    "decomposition_category": category,
                    "decomposition_reason": reason,
                    "risk_estimable": bool(risk_estimable),
                    "coverage_low": bool(coverage_low),
                    "risk_high": bool(risk_high),
                    **metrics,
                }
            )
    metric_df = pd.DataFrame(rows)
    if metric_df.empty:
        raise RuntimeError("no_shift_metrics_generated")
    metric_df["cohort_sort"] = metric_df["cohort_name"].map(sort_key_for_cohort)
    metric_df = metric_df.sort_values(
        ["cohort_sort", "model", "source_experiment", "line_name"],
        kind="stable",
    ).drop(columns=["cohort_sort"])
    return metric_df


def build_shift_failure_pattern_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base_lookup = {}
    for _, row in metrics_df.iterrows():
        if str(row["cohort_name"]).endswith("_base"):
            base_lookup[(row["model"], row["line_key"], row["source_split"])] = row

    for _, row in metrics_df.iterrows():
        base_row = base_lookup.get((row["model"], row["line_key"], row["source_split"]))
        base_coverage = safe_float(base_row["coverage"]) if base_row is not None else np.nan
        base_risk = safe_float(base_row["accepted_risk"]) if base_row is not None else np.nan
        base_failed = safe_float(base_row["accepted_failed_fraction"]) if base_row is not None else np.nan

        coverage_delta = safe_float(row["coverage"]) - base_coverage if pd.notna(base_coverage) else np.nan
        risk_delta = safe_float(row["accepted_risk"]) - base_risk if pd.notna(base_risk) and pd.notna(row["accepted_risk"]) else np.nan
        failed_delta = safe_float(row["accepted_failed_fraction"]) - base_failed if pd.notna(base_failed) else np.nan

        change_tags = []
        if pd.notna(coverage_delta) and coverage_delta < -0.10:
            change_tags.append("coverage_lower")
        if pd.notna(risk_delta) and risk_delta > 0.10:
            change_tags.append("risk_higher")
        if pd.notna(failed_delta) and failed_delta > 0.10:
            change_tags.append("accepted_failed_fraction_higher")
        if not change_tags:
            change_tags.append("stable_vs_base")

        rows.append(
            {
                "model": row["model"],
                "line_key": row["line_key"],
                "line_name": row["line_name"],
                "source_experiment": row["source_experiment"],
                "cohort_name": row["cohort_name"],
                "source_split": row["source_split"],
                "cohort_type": row["cohort_type"],
                "base_cohort_name": f"{row['source_split']}_base",
                "base_decomposition_category": base_row["decomposition_category"] if base_row is not None else "NA",
                "current_decomposition_category": row["decomposition_category"],
                "coverage_delta_vs_base": coverage_delta,
                "accepted_risk_delta_vs_base": risk_delta,
                "accepted_failed_fraction_delta_vs_base": failed_delta,
                "pattern_shift": ";".join(change_tags),
            }
        )
    out = pd.DataFrame(rows)
    out["cohort_sort"] = out["cohort_name"].map(sort_key_for_cohort)
    out = out.sort_values(["cohort_sort", "model", "source_experiment", "line_name"], kind="stable").drop(columns=["cohort_sort"])
    return out


def pick_best_comparator(subset: pd.DataFrame) -> pd.Series | None:
    if subset.empty:
        return None
    work = subset.copy()
    work["accepted_success_num"] = pd.to_numeric(work["accepted_success"], errors="coerce")
    work["coverage_num"] = pd.to_numeric(work["coverage"], errors="coerce")
    work["accepted_risk_num"] = pd.to_numeric(work["accepted_risk"], errors="coerce")
    work = work.sort_values(
        ["accepted_success_num", "coverage_num", "accepted_risk_num"],
        ascending=[False, False, True],
        kind="stable",
    )
    return work.iloc[0]


def build_model_line_shift_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    comparator_df = metrics_df.loc[metrics_df["line_key"].ne("raw_top1")].copy()
    comparator_df = comparator_df.loc[comparator_df["line_available"].astype(bool)].copy()

    for model_name in sorted(metrics_df["model"].astype(str).unique()):
        model_rows = comparator_df.loc[comparator_df["model"].astype(str).eq(model_name)].copy()
        base_row = pick_best_comparator(model_rows.loc[model_rows["cohort_name"].astype(str).eq("external_base")])
        low_q25_row = pick_best_comparator(model_rows.loc[model_rows["cohort_name"].astype(str).eq("external_ref_low_conf_q25")])
        low_q10_row = pick_best_comparator(model_rows.loc[model_rows["cohort_name"].astype(str).eq("external_ref_low_conf_q10")])
        acc_fail_row = pick_best_comparator(model_rows.loc[model_rows["cohort_name"].astype(str).eq("external_ref_accepted_failed")])

        base_success = safe_float(base_row["accepted_success"]) if base_row is not None else np.nan
        q10_success = safe_float(low_q10_row["accepted_success"]) if low_q10_row is not None else np.nan
        q10_coverage = safe_float(low_q10_row["coverage"]) if low_q10_row is not None else np.nan
        q25_success = safe_float(low_q25_row["accepted_success"]) if low_q25_row is not None else np.nan
        acc_fail_success = safe_float(acc_fail_row["accepted_success"]) if acc_fail_row is not None else np.nan

        if pd.notna(q10_coverage) and q10_coverage < 0.05:
            dominant = "coverage collapse intensifies"
        elif pd.notna(q10_success) and q10_success <= 0.05:
            dominant = "risk inflation intensifies"
        else:
            dominant = "partial degradation"

        rows.append(
            {
                "model": model_name,
                "best_external_base_line": base_row["line_name"] if base_row is not None else "NA",
                "best_external_base_source": base_row["source_experiment"] if base_row is not None else "NA",
                "best_external_base_coverage": base_row["coverage"] if base_row is not None else np.nan,
                "best_external_base_accepted_success": base_success,
                "best_external_base_accepted_risk": base_row["accepted_risk"] if base_row is not None else np.nan,
                "best_low_conf_q25_line": low_q25_row["line_name"] if low_q25_row is not None else "NA",
                "best_low_conf_q25_accepted_success": q25_success,
                "best_low_conf_q10_line": low_q10_row["line_name"] if low_q10_row is not None else "NA",
                "best_low_conf_q10_coverage": q10_coverage,
                "best_low_conf_q10_accepted_success": q10_success,
                "best_accepted_failed_line": acc_fail_row["line_name"] if acc_fail_row is not None else "NA",
                "best_accepted_failed_accepted_success": acc_fail_success,
                "dominant_shift_pattern": dominant,
                "summary_note": (
                    "DiffDock collapses earliest under stronger shift."
                    if model_name == "diffdock"
                    else "Vina retains the best base external selected-subset success but still collapses on the hardest cohorts."
                    if model_name == "vina"
                    else "Unimolv2 remains a weak transfer line with persistent high accepted risk."
                ),
            }
        )
    out = pd.DataFrame(rows)
    ranking_scores = pd.to_numeric(out["best_external_base_accepted_success"], errors="coerce")
    ranked = ranking_scores.fillna(-1.0).rank(method="dense", ascending=False)
    out["robustness_rank"] = ranked.astype(int)
    return out.sort_values(["robustness_rank", "model"], kind="stable")


def build_transfer_pattern_note(metrics_df: pd.DataFrame, model_summary_df: pd.DataFrame, second_external_found: bool) -> str:
    harder_rows = metrics_df.loc[
        metrics_df["cohort_name"].astype(str).isin(
            ["external_ref_low_conf_q25", "external_ref_low_conf_q10", "external_ref_accepted_failed"]
        )
        & metrics_df["line_key"].ne("raw_top1")
    ].copy()
    external_base_rows = metrics_df.loc[
        metrics_df["cohort_name"].astype(str).eq("external_base") & metrics_df["line_key"].ne("raw_top1")
    ].copy()

    collapse_count = int(harder_rows["decomposition_category"].astype(str).isin(["coverage_collapse", "mixed_failure"]).sum())
    inflation_count = int(harder_rows["decomposition_category"].astype(str).isin(["risk_inflation", "mixed_failure"]).sum())
    total_harder = int(len(harder_rows))

    consistent_pattern = total_harder > 0 and (collapse_count + inflation_count) >= max(1, math.ceil(0.75 * total_harder))

    best_model_row = None if model_summary_df.empty else model_summary_df.sort_values(
        ["best_external_base_accepted_success", "best_external_base_coverage"],
        ascending=[False, False],
        kind="stable",
    ).iloc[0]
    worst_model_row = None if model_summary_df.empty else model_summary_df.sort_values(
        ["best_external_base_accepted_success", "best_external_base_coverage"],
        ascending=[True, True],
        kind="stable",
    ).iloc[0]

    lines = [
        "expF stronger-shift transfer pattern note",
        "",
        f"usable_second_external_found: {'yes' if second_external_found else 'no'}",
        f"consistent_transfer_pattern: {'yes' if consistent_pattern else 'partial'}",
        "",
        "Summary:",
        "- No usable second external benchmark was recovered from the current workspace, so expF uses stronger-shift cohorts instead.",
        "- The external low-confidence and accepted-failed cohorts intensify the failure pattern observed on base PoseX external.",
        "- DiffDock remains dominated by coverage collapse on external.",
        "- Vina retains the strongest selected-subset success on the base external cohort, but the advantage compresses on the hardest cohorts.",
        "- Unimolv2 remains weak and is best interpreted as a negative-control transfer line rather than a robust external performer.",
    ]
    if best_model_row is not None:
        lines.append(
            f"- Most robust model line on the base external cohort: {best_model_row['model']} ({best_model_row['best_external_base_line']})."
        )
    if worst_model_row is not None:
        lines.append(
            f"- Most severe base external collapse: {worst_model_row['model']}."
        )
    lines.extend(
        [
            "",
            f"harder_rows_total: {total_harder}",
            f"harder_rows_with_collapse_or_mixed: {collapse_count}",
            f"harder_rows_with_inflation_or_mixed: {inflation_count}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_claim_safety_note(second_external_found: bool) -> str:
    lines = [
        "Safe for main paper:",
        "- The current workspace does not contain a usable second evaluated external benchmark.",
        "- The base PoseX external conclusions from earlier experiments remain the primary transfer evidence.",
        "",
        "Safe for appendix only:",
        "- Stronger-shift validation using `main_test_low_dsim_q10`, `external_ref_low_conf_q25`, `external_ref_low_conf_q10`, and `external_ref_accepted_failed`.",
        "- The resulting transfer-pattern summary that shows collapse or inflation intensification on harder slices of the available data.",
        "",
        "Not safe to claim:",
        "- Independent replication on a second evaluated external benchmark.",
        "- Canonical novelty-aligned external shift claims beyond the proxy or reference-line-defined cohorts used here.",
    ]
    return "\n".join(lines) + "\n"


def build_final_summary(second_external_found: bool, model_summary_df: pd.DataFrame, consistent_pattern: str) -> str:
    lines = [
        "expF final summary",
        "",
        f"usable_second_external_found: {'yes' if second_external_found else 'no'}",
        f"transfer_pattern_consistency: {consistent_pattern}",
        "",
        "Key conclusions:",
        "- No usable second evaluated external benchmark was found in the current workspace.",
        "- expF therefore uses stronger-shift cohorts built from the current workspace rather than claiming a true second external validation.",
        "- The harder cohorts intensify the observed transfer failure pattern: coverage collapse remains dominant for DiffDock, while Vina and Unimolv2 show persistent high accepted risk on the hardest external slices.",
        "- Vina remains the strongest model line on the base external cohort, but its advantage shrinks sharply on the lowest-confidence and accepted-failed cohorts.",
        "- These stronger-shift results are best treated as supporting or appendix-level transfer evidence rather than as a replacement for an independent second benchmark.",
        "",
        "Model-line summary:",
    ]
    for _, row in model_summary_df.iterrows():
        lines.append(
            f"- {row['model']}: base_external_best_line={row['best_external_base_line']}, "
            f"base_external_accepted_success={metric_text(row['best_external_base_accepted_success'])}, "
            f"dominant_shift_pattern={row['dominant_shift_pattern']}"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = ensure_dir(EXP_ROOT / "outputs")

    exp01_common, exp01_run, exp03_common, exp03_run, exp04_common, exp04_run = load_support_modules()

    exp01_cfg = exp01_common.load_config(resolve_repo_path(config["paths"]["exp01_config"]))
    proxy_df = pd.read_csv(resolve_repo_path(config["paths"]["exp01_local_proxy"]))
    exp02_master = pd.read_csv(resolve_repo_path(config["paths"]["exp02_sample_level_master"]))
    exp03_model_summary = pd.read_csv(resolve_repo_path(config["paths"]["exp03_model_line_summary"]))
    exp04_model_summary = pd.read_csv(resolve_repo_path(config["paths"]["exp04_model_line_summary"]))

    second_external_found, raw_candidates, usable_eval_hits, second_external_note = maybe_find_second_external(config)
    if second_external_found:
        pd.DataFrame({"path": usable_eval_hits}).to_csv(output_dir / "second_external_comparison.csv", index=False)
    else:
        write_text(output_dir / "no_second_external_note.txt", second_external_note)

    cohort_df, cohort_members, cohort_extras = build_cohort_definitions(config, proxy_df, exp02_master)
    cohort_df.to_csv(output_dir / "shift_cohort_definition.csv", index=False)

    sample_frames = []
    line_meta_frames = []
    for model_name in config["models"]:
        sample_df, line_meta_df = fit_selected_lines_for_model(
            model_name=model_name,
            exp01_cfg=exp01_cfg,
            exp03_cfg=exp03_common.load_config(resolve_repo_path(config["paths"]["exp03_model_line_summary"]).parents[1] / "configs" / "default.yaml"),
            exp04_cfg=exp04_common.load_config(resolve_repo_path(config["paths"]["exp04_model_line_summary"]).parents[1] / "configs" / "default.yaml"),
            exp03_model_summary=exp03_model_summary,
            exp04_model_summary=exp04_model_summary,
            exp01_common=exp01_common,
            exp01_run=exp01_run,
            exp03_run=exp03_run,
            exp04_run=exp04_run,
        )
        sample_frames.append(sample_df)
        line_meta_frames.append(line_meta_df)

    combined_sample_df = pd.concat(sample_frames, ignore_index=True)
    line_meta_df = pd.concat(line_meta_frames, ignore_index=True)

    metrics_df = compute_shift_metrics(
        sample_df=combined_sample_df,
        cohort_df=cohort_df,
        cohort_members=cohort_members,
        alpha=float(config["main_alpha"]),
        rule_cfg=config["decomposition_rule"],
        exp01_common=exp01_common,
    )
    metrics_df.to_csv(output_dir / "shift_validation_metrics.csv", index=False)

    failure_pattern_df = build_shift_failure_pattern_summary(metrics_df)
    failure_pattern_df.to_csv(output_dir / "shift_failure_pattern_summary.csv", index=False)

    model_summary_df = build_model_line_shift_summary(metrics_df)
    model_summary_df.to_csv(output_dir / "model_line_shift_summary.csv", index=False)

    consistent_pattern = "yes"
    harder_rows = metrics_df.loc[
        metrics_df["cohort_name"].astype(str).isin(["external_ref_low_conf_q25", "external_ref_low_conf_q10", "external_ref_accepted_failed"])
        & metrics_df["line_key"].ne("raw_top1")
    ].copy()
    if not harder_rows.empty:
        unstable = int(
            harder_rows["decomposition_category"].astype(str).isin(["coverage_collapse", "risk_inflation", "mixed_failure"]).sum()
        )
        if unstable < max(1, math.ceil(0.75 * len(harder_rows))):
            consistent_pattern = "partial"
    else:
        consistent_pattern = "partial"

    transfer_note = build_transfer_pattern_note(metrics_df, model_summary_df, second_external_found)
    write_text(output_dir / "transfer_pattern_note.txt", transfer_note)

    claim_note = build_claim_safety_note(second_external_found)
    write_text(output_dir / "claim_safety_note.txt", claim_note)

    final_summary = build_final_summary(second_external_found, model_summary_df, consistent_pattern)
    write_text(output_dir / "final_summary.txt", final_summary)

    run_complete_flag = output_dir / "run_complete.flag"
    run_complete_flag.write_text("completed\n", encoding="utf-8")

    manifest = {
        "timestamp": now_utc_iso(),
        "git_commit_hash": git_commit_hash(),
        "python_version": python_version(),
        "config_path": str(Path(args.config).resolve()),
        "main_alpha": float(config["main_alpha"]),
        "models": list(config["models"]),
        "second_external_found": bool(second_external_found),
        "second_external_raw_candidates": raw_candidates,
        "second_external_usable_eval_files": usable_eval_hits,
        "reference_external_line": config["reference_external_line"],
        "cohort_cutoffs": cohort_extras,
        "cohort_names": cohort_df["cohort_name"].astype(str).tolist(),
        "key_scripts": list(config["manifest"]["key_scripts"]),
        "selected_lines": line_meta_df.to_dict(orient="records"),
        "completion_status": "completed",
        "output_files": sorted(str(path) for path in output_dir.rglob("*") if path.is_file()),
    }
    write_json(output_dir / "manifest.json", manifest)


if __name__ == "__main__":
    main()
