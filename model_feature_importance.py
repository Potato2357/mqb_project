#!/usr/bin/env python3
"""
This script measures and plots out held-out permutation importance and Cox hazard ratios (linear coxPH model only) for supervised learning models run in rfs_hparam_search.py.
It should be run after hparam_search and summarize_results.

Use the top one validation-ranked configuration across all 5 folds for each algorithm, and write the plots
and supporting files directly to each model's feature_importance directory.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'clinical_importance_mpl'))
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored
from threadpoolctl import threadpool_limits

from clinical_only_data import (
    CLINICAL_COLUMNS,
    DEFAULT_SPLIT_ROOT,
    validate_five_fold_splits,
    load_clinical_data,
)
from rfs_hparam_search import DEFAULT_OUTPUT_ROOT, MODEL_NAMES, fit_candidate, predict_risk


FEATURE_GROUPS = {
    'Age': ('age',),
    'Gender': ('gender',),
    'Family history of melanoma': ('fam hist of MM',),
    'Stage': ('Stage IB', 'Stage IIA', 'Stage IIB', 'Stage IIC', 'StageIII'),
    'Thickness': ('thickness',),
    'Ulceration': ('ulceration',),
    'Histologic subtype': ('SSM', 'Nodular', 'Acral', 'NOS'),
}
COX_CONTRASTS = {
    'age': ('Age at diagnosis (+10 years)', 10),
    'gender': ('Gender (female vs male)', 1),
    'fam hist of MM': ('Family history of melanoma (yes vs no)', 1),
    'Stage IB': ('Stage IB vs IA', 1),
    'Stage IIA': ('Stage IIA vs IA', 1),
    'Stage IIB': ('Stage IIB vs IA', 1),
    'Stage IIC': ('Stage IIC vs IA', 1),
    'StageIII': ('Stage III vs IA', 1),
    'thickness': ('Breslow thickness (+1 mm)', 1),
    'ulceration': ('Ulceration (present vs absent)', 1),
    'SSM': ('SSM', 1),
    'Nodular': ('Nodular', 1),
    'Acral': ('Acral', 1),
    'NOS': ('NOS', 1),
}
MODEL_LABELS = {
    'cox': 'Cox proportional hazards',
    'survival_svm': 'Survival SVM',
    'rsf': 'Random survival forest',
    'xgboost_cox': 'XGBoost Cox',
    'clinical_net': 'Clinical neural network',
}



@dataclass(frozen=True)
class FixedConfig:
    config_id: str
    params: dict
    mean_val_cindex: float
    val_cindex_by_fold: dict[int, float]
    source: Path

# Retrieve the top 1 configuration based on validation C index in upstream model result summarization
def select_fixed_config(model_dir, model_name):
    from summarize_results import top5_validation_configs

    ranking = top5_validation_configs(model_dir.parent, 'rfs', [model_name], top_n=1)
    winner = ranking.loc[ranking.validation_rank.eq(1)].iloc[0]
    source = model_dir / 'search_config_fold_metrics.csv'
    search = pd.read_csv(source)
    chosen = search.loc[search.config_id.eq(winner.config_id)]
    if sorted(chosen.fold) != list(range(5)) or not chosen.status.eq('OK').all():
        raise ValueError(f'Expected five successful folds for {winner.config_id} in {source}')
    return FixedConfig(str(winner.config_id), json.loads(winner.config_json),
                       float(winner.val_metric_mean), chosen.set_index('fold').val_cindex.to_dict(), source)


def neural_predictor(model):
    import torch

    model.eval()

    def predict(matrix):
        with torch.inference_mode():
            return model(torch.as_tensor(matrix)).reshape(-1).numpy()

    return predict

##################################################
# Compute cox HR for linear CoxPH regression model
##################################################
def cox_fold_hazard_ratios(estimator, preprocessor, train, fold, config_id):
    coefficients = np.asarray(estimator.coef_, dtype=float)
    columns = preprocessor.get_feature_names_out()
    if coefficients.shape != columns.shape or not np.isfinite(coefficients).all():
        raise ValueError(f'Invalid Cox coefficients in fold {fold}')
    references = {
        column: int(train.loc[:, list(group)].eq(0).all(axis=1).sum())
        for group in (FEATURE_GROUPS['Stage'], FEATURE_GROUPS['Histologic subtype'])
        for column in group
    }
    rows = []
    for column, coefficient in zip(columns, coefficients):
        label, increment = COX_CONTRASTS[column]
        train_sd = None
        n_level = n_reference = None
        available = True
        if column in preprocessor.continuous_stats_:
            _, train_sd = preprocessor.continuous_stats_[column]
            log_hr = coefficient * increment / train_sd
        else:
            if not train[column].isin([0, 1]).all():
                raise ValueError(f'Expected a 0/1 Cox indicator: {column}, fold {fold}')
            n_level = int(train[column].eq(1).sum())
            n_reference = references.get(column, len(train) - n_level)
            available = n_level > 0 and n_reference > 0
            log_hr = coefficient if available else np.nan
        hazard_ratio = float(np.exp(log_hr))
        if available and (not np.isfinite(hazard_ratio) or hazard_ratio <= 0):
            raise ValueError(f'Invalid Cox hazard ratio for {column}, fold {fold}')
        rows.append(dict(feature=column, contrast=label, fold=fold, config_id=config_id,
                         coefficient_model_scale=coefficient, training_sd=train_sd,
                         raw_increment=increment, n_train_level=n_level, n_train_reference=n_reference,
                         contrast_available=available, log_hazard_ratio=log_hr, hazard_ratio=hazard_ratio))
    return rows


def refit_fixed_fold(model_name, fixed_config, fold, splits, fit_seed):
    train, val = splits['train'], splits['val']
    if model_name == 'clinical_net':
        import torch

        torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        preprocessor, model, _ = fit_candidate(model_name, fixed_config.params, train, val, fit_seed + fold, 1)
        risks = predict_risk(model_name, preprocessor, model, val)
    val_cindex = concordance_index_censored(val.rec_label.to_numpy(bool), val.RFS.to_numpy(float), risks)[0]
    saved = fixed_config.val_cindex_by_fold[fold]
    np.testing.assert_allclose(val_cindex, saved, rtol=0, atol=1e-4 if model_name == 'clinical_net' else 1e-7,
                               err_msg=f'{model_name}/{fixed_config.config_id}: validation C-index in fold {fold}')
    audit = dict(saved_val_cindex=saved, refit_val_cindex=float(val_cindex))
    return preprocessor, model, audit

##################################################
# Compute permutation-based feature importance
##################################################
def fold_importance(model_name, fold, splits, repeats, seed, fixed_config, fit_seed):
    config_id = fixed_config.config_id
    preprocessor, model, audit = refit_fixed_fold(model_name, fixed_config, fold, splits, fit_seed)
    predict = neural_predictor(model) if model_name == 'clinical_net' else model.predict

    if tuple(preprocessor.get_feature_names_out()) != CLINICAL_COLUMNS:
        raise ValueError(f'Unexpected feature order for {model_name}/{config_id} in fold {fold}')
    test = splits['test']
    matrix = np.ascontiguousarray(preprocessor.transform(test), dtype=np.float32)
    events = test.rec_label.to_numpy(dtype=bool)
    duration = test.RFS.to_numpy(dtype=float)

    def score(risks):
        return float(concordance_index_censored(events, duration, risks)[0])

    risks = predict(matrix)
    baseline = score(risks)

    # Reuse row permutations across features and models on the same fold.
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold]))
    #Generate shuffled row orders for the number of permutations demanded (repeats, default=30)
    permutations = [rng.permutation(len(test)) for _ in range(repeats)]
    records = []
    #For each feature group, only shuffle the values of this feature group based on the shuffled row orders (permutations), keep all other feature groups values unchanged
    for feature, columns in FEATURE_GROUPS.items():
        indices = [CLINICAL_COLUMNS.index(column) for column in columns]
        values = matrix[:, indices]
        n_distinct = len(np.unique(values, axis=0))
        drops = np.zeros(repeats, dtype=float)
        if n_distinct > 1:
            shuffled = matrix.copy()
            for repeat, order in enumerate(permutations):
                shuffled[:, indices] = values[order]
                #For each permutation, document C-index delta
                drops[repeat] = baseline - score(predict(shuffled))
        records.append(dict(feature=feature, source_columns=' | '.join(columns), fold=fold,
                            config_id=config_id, n_test=len(test),
                            n_events=int(events.sum()), n_distinct_vectors=n_distinct,
                            baseline_test_cindex=baseline, n_repeats=repeats,
                            mean_cindex_drop=float(drops.mean()),
                            permutation_sd=float(drops.std(ddof=1)), **audit))
    hazard_ratios = []
    if model_name == 'cox':
        hazard_ratios = cox_fold_hazard_ratios(
            model, preprocessor, splits['train'], fold, config_id)
    return records, hazard_ratios


def plot_importance(summary, path, model_name, cohort, fixed_config):
    fig, ax = plt.subplots(figsize=(9.2, 4.8), layout='constrained')
    means = summary.mean_cindex_drop.to_numpy()
    colors = np.where(means >= 0, '#267095', '#c46a38')
    ax.barh(summary.feature, means, xerr=summary.fold_sd, color=colors,
            error_kw=dict(ecolor='#303030', capsize=3, lw=1))
    ax.invert_yaxis()
    ax.axvline(0, color='#303030', lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.22)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    cohort_label = 'All patients' if cohort == 'all' else 'Stage I'
    subtitle = f'{cohort_label} test cohort | Fixed config: {fixed_config.config_id}'
    ax.set_title(f'{MODEL_LABELS[model_name]} feature importance\n{subtitle}', loc='left')
    ax.set_xlabel('Mean decrease in held-out Harrell C-index\nError bars: ±1 SD across five test folds')
    fig.savefig(path, dpi=200)
    plt.close(fig)



#########################################################################################
# Plot permutation-based feature importance for all models, and HR for linear CoxPH
#########################################################################################
def plot_cox_hazard_ratios(details, path, cohort, fixed_config):
    plotted = details.loc[details.contrast_available]
    groups = list(plotted.groupby('contrast', sort=False))
    fig, ax = plt.subplots(figsize=(9.5, 2.2 + .35 * len(groups)), layout='constrained')
    for index, (_, rows) in enumerate(groups):
        # Offsets keep identical fold estimates visible without moving their HRs.
        ax.scatter(rows.log_hazard_ratio, index + (rows.fold - 2) * .082,
                   color='#267095', s=20, alpha=.7, label='Fold model' if index == 0 else None)
        ax.scatter(rows.log_hazard_ratio.median(), index, color='#182830', marker='D',
                   s=31, edgecolors='white', linewidths=.6, zorder=4,
                   label='Median across folds' if index == 0 else None)
    ax.axvline(0, color='#555555', ls='--', lw=1)
    ax.set_yticks(range(len(groups)), [label for label, _ in groups])
    ax.set_ylim(len(groups) - .5, -.5)
    low, high = ax.get_xlim()
    ax.set_xlim(min(low, -.1), max(high, .1))
    # Draw in log-HR coordinates and label the axis in hazard-ratio units.
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda log_hr, _: f'{np.exp(log_hr):.3g}'))
    ax.set_xlabel('Fitted hazard ratio (log scale)')
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.22)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    cohort_label = 'All patients' if cohort == 'all' else 'Stage I'
    subtitle = f'{cohort_label} cohort | Fixed config: {fixed_config.config_id}'
    fig.suptitle(f'Cox proportional hazards coefficients\n{subtitle}',
                 x=.02, ha='left', fontsize=14)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncol=2, frameon=False,
              fontsize=9, borderaxespad=0)
    fig.savefig(path, dpi=200)
    plt.close(fig)


##################################################
# Activate the feature importance computation workflow
##################################################
def run_model(args, cohort, model_name):
    model_dir = args.results_root / cohort / args.run_id / model_name
    manifest_path = model_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    expected = ('rfs', cohort, args.run_id, model_name)
    if tuple(manifest[key] for key in ('task', 'cohort', 'run_id', 'model')) != expected:
        raise ValueError(f'Run does not match the requested task/cohort/model: {manifest_path}')
    if sorted(manifest['folds']) != list(range(5)) or tuple(manifest['features']) != CLINICAL_COLUMNS:
        raise ValueError(f'Expected the original five folds and feature columns: {manifest_path}')
    split_root = manifest['split_root']
    split_root = DEFAULT_SPLIT_ROOT if split_root == 'default CLAM_csv root' else Path(split_root)
    patients = load_clinical_data(manifest['clinical_csv'])
    folds = validate_five_fold_splits(cohort, patients, split_root)
    fixed_config = select_fixed_config(model_dir, model_name)
    fit_seed = int(manifest['seed'])
    output = model_dir / 'feature_importance'
    print(f'{cohort}/{model_name}: fixed {fixed_config.config_id} '
          f'(mean validation C-index {fixed_config.mean_val_cindex:.6f})', flush=True)
    records, hazard_ratios = [], []
    for fold, splits in enumerate(folds):
        fold_records, fold_ratios = fold_importance(
            model_name, fold, splits, args.repeats, args.seed, fixed_config, fit_seed)
        records.extend(fold_records)
        hazard_ratios.extend(fold_ratios)
        print(f'{cohort}/{model_name}: verified and scored fold {fold}', flush=True)

    details = pd.DataFrame(records)
    summary = details.groupby(['feature', 'source_columns'], as_index=False).agg(
        mean_cindex_drop=('mean_cindex_drop', 'mean'),
        fold_sd=('mean_cindex_drop', 'std'),
        folds=('fold', 'size'),
    ).sort_values(['mean_cindex_drop', 'feature'], ascending=[False, True])
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.feature_importance_', dir=output) as temp:
        staging = Path(temp)
        plot_importance(summary, staging / 'feature_importance.png', model_name, cohort, fixed_config)
        summary.to_csv(staging / 'feature_importance_summary.csv', index=False)
        details.to_csv(staging / 'feature_importance_by_fold.csv', index=False)
        if hazard_ratios:
            ratio_details = pd.DataFrame(hazard_ratios)
            plot_cox_hazard_ratios(ratio_details, staging / 'cox_hazard_ratios.png', cohort, fixed_config)
            ratio_details.to_csv(staging / 'cox_hazard_ratios_by_fold.csv', index=False)
        for artifact in staging.iterdir():
            artifact.replace(output / artifact.name)
    print(f'Saved {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=DEFAULT_OUTPUT_ROOT / 'rfs',
                        help='RFS results directory containing the cohort folders')
    parser.add_argument('--run-id', default='clinical_only_29490691')
    parser.add_argument('--cohort', nargs='+', choices=('all', 'stageI'), default=('all', 'stageI'))
    parser.add_argument('--model', nargs='+', choices=MODEL_NAMES, default=MODEL_NAMES)
    # Keep existing fixed-config invocations valid.
    parser.add_argument('--config-selection', choices=('best-mean-validation',), help=argparse.SUPPRESS)
    parser.add_argument('--repeats', type=int, default=30, help='Permutations per feature and fold')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 2 or args.seed < 0:
        parser.error('--repeats must be at least 2 and --seed must be nonnegative')
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        parser.error('--run-id must be a single directory name')
    for cohort in args.cohort:
        for model_name in args.model:
            run_model(args, cohort, model_name)


if __name__ == '__main__':
    main()
