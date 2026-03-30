from __future__ import annotations

import csv
import gzip
import sys
import tarfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    'README.md',
    'requirements.txt',
    'docs/mapping_to_paper.md',
    'docs/reproducibility_scope.md',
    'inputs/archived/handoff_pose_mainline.tar.gz',
    'inputs/benchmarks/posex_self_dock_benchmark.csv',
    'inputs/benchmarks/astex_benchmark.csv',
    'paper_assets/main_text_core/table_thresholds.csv',
    'paper_assets/main_text_core/table_risk_control_plinder.csv',
    'paper_assets/main_text_core/table_risk_control_posex.csv',
    'paper_assets/exp04_05/results_paragraph_en.md',
    'paper_assets/exp04_05/compact_main_table.tex',
    'experiments/exp01_novelty_aware_risk_control/configs/default.yaml',
    'experiments/exp01_novelty_aware_risk_control/scripts/run_experiment.py',
    'experiments/exp01_novelty_aware_risk_control/outputs/summary_main_metrics.csv',
    'experiments/exp02_posex_failure_taxonomy/outputs/posex_sample_level_master.csv.gz',
    'experiments/exp03_verifier_reranker_baseline/scripts/run_verifier_baselines.py',
    'experiments/exp03_verifier_reranker_baseline/outputs/raw_vs_reranker_vs_acceptance.csv',
    'experiments/exp04_05_baselines_ablation/scripts/run_exp04_05.py',
    'experiments/exp04_05_baselines_ablation/outputs/baseline_vs_exp01_comparison.csv',
    'experiments/expF_stronger_shift_validation/scripts/run_expf.py',
    'experiments/expF_stronger_shift_validation/outputs/shift_validation_metrics.csv',
]
DISALLOWED_PATH_TOKENS = ['step', 'feedback', 'chat_reports', '.bak', '.bad']
DISALLOWED_CONTENT_TOKENS = [
    '/home' + '/test' + '/wsk',
    'handoff_pose_mainline_' + 'next_dialogue',
    'artifacts/' + 'step',
    'make-' + 'step',
    'verify-' + 'step',
]
TEXT_SUFFIXES = {'.md', '.txt', '.py', '.yaml', '.yml', '.csv', '.tex'}


def iter_text_files():
    for path in REPO_ROOT.rglob('*'):
        if not path.is_file():
            continue
        if path.name == '.gitignore':
            yield path
            continue
        if path.name == 'check_repo_closure.py':
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            yield path


def has_cjk(text: str) -> bool:
    return any('\u4e00' <= ch <= '\u9fff' for ch in text)


def check_required_files(errors: list[str]) -> None:
    for rel in REQUIRED_FILES:
        if not (REPO_ROOT / rel).exists():
            errors.append(f'missing_required_file:{rel}')


def check_paths(errors: list[str]) -> None:
    for path in REPO_ROOT.rglob('*'):
        rel = path.relative_to(REPO_ROOT).as_posix()
        parts = [part.lower() for part in path.parts]
        if any(token == part for token in DISALLOWED_PATH_TOKENS for part in parts):
            errors.append(f'disallowed_path_token:{rel}')
        if has_cjk(rel):
            errors.append(f'cjk_path:{rel}')


def check_text_content(errors: list[str]) -> None:
    for path in iter_text_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding='utf-8', errors='replace')
        if has_cjk(text):
            errors.append(f'cjk_content:{rel}')
        for token in DISALLOWED_CONTENT_TOKENS:
            if token in text:
                errors.append(f'disallowed_content_token:{rel}:{token}')


def check_configs(errors: list[str]) -> None:
    config_paths = [
        REPO_ROOT / 'experiments/exp01_novelty_aware_risk_control/configs/default.yaml',
        REPO_ROOT / 'experiments/exp03_verifier_reranker_baseline/configs/default.yaml',
        REPO_ROOT / 'experiments/exp04_05_baselines_ablation/configs/default.yaml',
        REPO_ROOT / 'experiments/expF_stronger_shift_validation/configs/default.yaml',
    ]
    for cfg_path in config_paths:
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        for rel in (cfg.get('paths') or {}).values():
            if isinstance(rel, str) and not (REPO_ROOT / rel).exists():
                errors.append(f'config_missing_path:{cfg_path.relative_to(REPO_ROOT).as_posix()}:{rel}')


def check_handoff_archive(errors: list[str]) -> None:
    tar_path = REPO_ROOT / 'inputs/archived/handoff_pose_mainline.tar.gz'
    with tarfile.open(tar_path, 'r:gz') as tar:
        members = [m.name for m in tar.getmembers() if m.isfile()]
    if not members:
        errors.append('handoff_archive_empty')
    for name in members[:20]:
        if not name.startswith('handoff_pose_mainline/'):
            errors.append(f'handoff_member_prefix_error:{name}')
            break


def check_csv_shapes(errors: list[str]) -> None:
    csv_checks = {
        'experiments/exp01_novelty_aware_risk_control/outputs/summary_main_metrics.csv': {'model', 'method', 'alpha', 'scope'},
        'experiments/exp03_verifier_reranker_baseline/outputs/raw_vs_reranker_vs_acceptance.csv': {'model', 'scope', 'source_method'},
        'experiments/exp04_05_baselines_ablation/outputs/baseline_vs_exp01_comparison.csv': {'model', 'scope', 'alpha', 'exp01_best_method'},
        'experiments/expF_stronger_shift_validation/outputs/shift_validation_metrics.csv': {'model', 'cohort_name', 'source_experiment'},
    }
    for rel, required_cols in csv_checks.items():
        with open(REPO_ROOT / rel, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            if not required_cols.issubset(cols):
                errors.append(f'csv_missing_columns:{rel}:{sorted(required_cols - cols)}')
            first = next(reader, None)
            if first is None:
                errors.append(f'csv_empty:{rel}')
    with gzip.open(REPO_ROOT / 'experiments/exp02_posex_failure_taxonomy/outputs/posex_sample_level_master.csv.gz', 'rt', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        needed = {'sample_id', 'model', 'method', 'alpha', 'scope', 'sample_level_source_raw_eval'}
        if not needed.issubset(cols):
            errors.append('exp02_master_missing_columns')
        first = next(reader, None)
        if first is None:
            errors.append('exp02_master_empty')
        elif 'handoff_pose_mainline_' + 'next_dialogue' in str(first.get('sample_level_source_raw_eval', '')):
            errors.append('exp02_master_unsanitized_handoff_name')


def main() -> int:
    errors: list[str] = []
    check_required_files(errors)
    check_paths(errors)
    check_text_content(errors)
    check_configs(errors)
    check_handoff_archive(errors)
    check_csv_shapes(errors)
    if errors:
        print('PUBLIC REPO CLOSURE CHECK: FAILED')
        for item in errors:
            print(item)
        return 1
    print('PUBLIC REPO CLOSURE CHECK: PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
