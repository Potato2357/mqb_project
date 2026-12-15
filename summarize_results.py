#!/usr/bin/env python3
"""
This script summarizes results generated for both binary and survival (time-to-event) model. It should be activated after the model runs defined in rfs/binary_hparam_search.py are completed.
For the mqb project, only the survival branch is used, configure task='survival'.
"""

"""
Script task description (detailed):
Summarize validation-ranked clinical-only configurations for one completed run.

Per family, rank configurations by their arithmetic mean validation metric over
five folds, descending; break ties by config_id. Binary composite is
0.4 * AUROC + 0.6 * normalized AUPRC; survival uses Harrell C-index.
Binary figures display AUROC (red, upper panel) and normalized AUPRC (blue,
lower panel); the composite is used for configuration selection only.
Survival figures display the test Harrell C-index for the top five configs
ranked by mean validation Harrell C-index. Family names have a second italic
line showing the total unique configurations actually run for that family.
--plots-only reuses saved fold scores after checking the current rankings.

Produce box whisker plots two test distributions per family:
1. Five dots: each top-five configuration's arithmetic mean over test folds.
2. Five dots: the five test folds of the single validation-rank-one config.

All-trained runs also evaluate the same choices on their Stage I test subset.
Selection and plot order use validation scores only. Fits use the original train
partitions, seeds, preprocessing, and validation-based early stopping.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/clinical_only_summary_mpl')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import TextArea, VPacker, AnnotationBbox
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sksurv.metrics import concordance_index_censored

#Define your own root dirs of project and desired output
PROJECT_ROOT = xxx
DEFAULT_OUTPUT_ROOT = xxx


SELECTION_METRIC = {'binary': 'val_composite', 'rfs': 'val_cindex'}
TEST_METRIC = {'binary': 'test_composite', 'rfs': 'test_cindex'}
METRIC_PANELS = {
    'binary': (('test_auc', 'AUROC', '#d62728'),
               ('test_norm_auprc', 'Normalized AUPRC', '#1f77b4')),
    'rfs': (('test_cindex', 'Test Harrell C-index', '#438b80'),),
}
EPS = 1e-8

#Define the number of top configurations (hyperparameter combinations) you want to display
TOP_N = 5
FOLDS = set(range(5))
LEGACY_FILES = (
    'all_model_fold_metrics.csv', 'model_summary.csv',
    'validation_selected_models_by_fold.csv', 'validation_selected_oof_test_predictions.csv',
    'test_metrics_by_model.png', 'stageI_test_metrics_by_model.png',
    'stageI_test_fold_metrics.csv', 'stageI_test_model_summary.csv',
)


def top5_validation_configs(run_dir: Path, task: str, models: list[str], *, top_n: int = TOP_N) -> pd.DataFrame:
    """Rank the requested number of complete configurations per family (five by default)."""
    ranked = []
    for model in models:
        folder = run_dir / model
        if task == 'binary':
            frame = pd.read_csv(folder / 'config_validation_ranking.csv').rename(columns={
                'val_composite_mean': 'val_metric_mean', 'val_composite_std': 'val_metric_std'})
        else:
            search = pd.read_csv(folder / 'search_config_fold_metrics.csv')
            if search.duplicated(['config_id', 'fold']).any():
                raise ValueError(f'{model}: duplicate search config/fold rows')
            search = search.loc[search.status.eq('OK') & np.isfinite(search.val_cindex)]
            if search.groupby('config_id').params.nunique().gt(1).any():
                raise ValueError(f'{model}: configuration parameters differ across folds')
            frame = (search.groupby(['config_id', 'params'], as_index=False)
                     .agg(n_folds=('fold', 'nunique'), val_metric_mean=('val_cindex', 'mean'),
                          val_metric_std=('val_cindex', 'std'))
                     .rename(columns={'params': 'config_json'}))
        if frame.config_id.duplicated().any():
            raise ValueError(f'{model}: duplicate configuration IDs in ranking')
        frame = frame.loc[frame.n_folds.eq(5) & np.isfinite(frame.val_metric_mean)]
        frame = frame.sort_values(['val_metric_mean', 'config_id'], ascending=[False, True]).head(top_n).copy()
        if len(frame) != top_n:
            raise ValueError(f'{model}: fewer than {top_n} complete configurations')
        frame.insert(0, 'validation_rank', np.arange(1, top_n + 1))
        frame.insert(0, 'model', model)
        ranked.append(frame[['model', 'validation_rank', 'config_id', 'config_json',
                             'val_metric_mean', 'val_metric_std']])
    return pd.concat(ranked, ignore_index=True)


def configuration_run_audit(run_dir, task, models):
    """Count each recorded hyperparameter configuration once across folds."""
    audit = {}
    for model in models:
        folder = run_dir / model
        paths = (sorted((folder / 'search').glob('fold_*/validation_metrics.csv'))
                 if task == 'binary' else [folder / 'search_config_fold_metrics.csv'])
        if not paths:
            raise FileNotFoundError(f'No search records: {folder}')
        search = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        if search.config_id.isna().any() or search.duplicated(['config_id', 'fold']).any():
            raise ValueError(f'{model}: invalid or duplicate search config/fold IDs')
        count = int(search.config_id.nunique())
        if count < 5:
            raise ValueError(f'{model}: at least five recorded configurations required')
        audit[model] = dict(n_configs_run=count, sources=[str(path) for path in paths])
    return audit


def load_saved_top5_test_metrics(run_dir, task, cohort, ranking):
    """Reuse scored configurations only if they still match current validation choices."""
    saved = pd.read_csv(run_dir / 'summaries/top5_validation_configs.csv')
    keys = ['model', 'validation_rank', 'config_id']
    old = saved.sort_values(keys).reset_index(drop=True)
    current = ranking.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(old[keys], current[keys], check_dtype=False)
    np.testing.assert_allclose(old.val_metric_mean, current.val_metric_mean, rtol=0, atol=1e-12)
    for previous, expected in zip(old.config_json, current.config_json):
        if json.loads(previous) != json.loads(expected):
            raise ValueError('Saved configuration parameters differ from current search ranking')
    frames = []
    names = ['top5_test_fold_metrics.csv']
    if cohort == 'all':
        names.append('stageI_top5_test_fold_metrics.csv')
    for name in names:
        frame = pd.read_csv(run_dir / 'summaries' / name)
        # config_means verifies five distinct, finite test folds for each configuration.
        means = config_means(frame, task).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(means[keys], current[keys], check_dtype=False)
        np.testing.assert_allclose(means.val_metric_mean, current.val_metric_mean, rtol=0, atol=1e-12)
        frames.append(frame)
    return frames[0], frames[1] if len(frames) == 2 else None


def format_family_axis(ax, models, config_counts):
    """Family name followed by an italic total-run count on its own line."""
    ax.set_xticks(np.arange(1, len(models) + 1), [''] * len(models))
    for position, model in enumerate(models, 1):
        name = TextArea(model, textprops={'fontsize': 11})
        count = TextArea(f'{config_counts[model]} configs',
                         textprops={'fontsize': 8.5, 'fontstyle': 'italic'})
        label = VPacker(children=[name, count], align='center', pad=0, sep=3)
        artist = AnnotationBbox(label, (position, 0), xycoords=ax.get_xaxis_transform(),
                               xybox=(0, -9), boxcoords='offset points', box_alignment=(.5, 1),
                               frameon=False, annotation_clip=False)
        artist.set_gid(f'family-label:{model}')
        ax.add_artist(artist)
    ax.set_xlabel('Model family (ordered by mean validation score of its best configuration)',
                  fontsize=10, labelpad=40)


def _test_scores(task: str, patients: pd.DataFrame, scores: np.ndarray) -> dict:
    """Score a fixed partition; also used by add_clinical_only_to_display.py."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(patients) or not np.isfinite(scores).all():
        raise ValueError('Nonfinite or mismatched predictions')
    result = dict(test_n_patients=len(patients))
    if task == 'binary':
        labels = patients.rec_label.to_numpy(int)
        if len(np.unique(labels)) != 2:
            raise ValueError('Binary metrics require both recurrence classes')
        prevalence = float(labels.mean())
        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))
        normalized = float((ap - prevalence) / (1.0 - prevalence + EPS))
        result.update(test_n_rec=int(labels.sum()), test_auc=auc, test_auprc=ap,
                      test_norm_auprc=normalized, test_composite=.4 * auc + .6 * normalized)
    else:
        event = patients.rec_label.to_numpy(bool)
        duration = patients.RFS.to_numpy(float)
        if not event.any() or not np.isfinite(duration).all():
            raise ValueError('RFS metrics require events and finite follow-up')
        result.update(test_n_events=int(event.sum()),
                      test_cindex=float(concordance_index_censored(event, duration, scores)[0]))
    return result


def load_models(run_dir, task, cohort, run_id, required_models):
    completion_file = 'search_config_fold_metrics.csv' if task == 'rfs' else 'summary.json'
    models = sorted(p.name for p in run_dir.iterdir() if p.is_dir() and (p / completion_file).is_file())
    if not models or set(required_models) - set(models):
        raise ValueError(f'No completed models or missing required families: {sorted(set(required_models) - set(models))}')
    for model in models:
        folder = run_dir / model
        manifest = json.loads((folder / 'manifest.json').read_text())
        metadata = [manifest]
        if task == 'binary':
            metadata.append(json.loads((folder / 'summary.json').read_text()))
        for source in metadata:
            for key, expected in dict(task=task, cohort=cohort, run_id=run_id, model=model).items():
                if source.get(key) != expected:
                    raise ValueError(f'{model}: {key} does not match requested run')
        if task == 'rfs':
            search = pd.read_csv(folder / completion_file)
            successful = search.loc[search.status.eq('OK') & np.isfinite(search.val_cindex)]
            if (sorted(manifest.get('folds', [])) != sorted(FOLDS) or set(search.fold) != FOLDS
                    or set(successful.fold) != FOLDS or search.duplicated(['config_id', 'fold']).any()):
                raise ValueError(f'{model}: five complete, distinct validation search folds are required')
        else:
            folds = pd.read_csv(folder / 'fold_metrics.csv')
            if len(folds) != 5 or set(folds.fold) != FOLDS or metadata[1].get('n_folds') != 5:
                raise ValueError(f'{model}: five completed test folds are required')
    return models


def refit_top5_test_metrics(run_dir: Path, task: str, cohort: str,
                            ranking: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Evaluate globally ranked configs on original test folds and Stage I subsets."""
    from clinical_only_data import CLINICAL_COLUMNS, load_clinical_data, load_fold
    if task == 'binary':
        import binary_hparam_search as search
    else:
        import rfs_hparam_search as search
    import torch
    torch.set_num_threads(1)
    manifests = {model: json.loads((run_dir / model / 'manifest.json').read_text())
                 for model in ranking.model.unique()}
    clinical_paths = {item['clinical_csv'] for item in manifests.values()}
    split_roots = {str(item.get('split_root')) for item in manifests.values()}
    if len(clinical_paths) != 1 or len(split_roots) != 1:
        raise ValueError('Model families must share clinical inputs and split roots')
    root = split_roots.pop()
    split_root = None if root in ('None', 'default CLAM_csv root') else Path(root)
    clinical = load_clinical_data(path=Path(clinical_paths.pop()))
    validation = {}
    for model in manifests:
        folder = run_dir / model
        frame = (pd.concat([pd.read_csv(folder / 'search' / f'fold_{fold}' / 'validation_metrics.csv')
                            for fold in range(5)], ignore_index=True) if task == 'binary'
                 else pd.read_csv(folder / 'search_config_fold_metrics.csv'))
        if frame.duplicated(['config_id', 'fold']).any():
            raise ValueError(f'{model}: duplicate config/fold search records')
        validation[model] = frame.set_index(['config_id', 'fold'])
    all_rows, stagei_rows = [], []
    for fold in range(5):
        parts = load_fold(cohort, fold, clinical, split_root=split_root)
        train, val, test = (parts[part] for part in ('train', 'val', 'test'))
        stagei = test.loc[test.StageI.eq(1)] if cohort == 'all' else None
        for choice in ranking.itertuples(index=False):
            config = json.loads(choice.config_json)
            saved = validation[choice.model].loc[(choice.config_id, fold)]
            params = saved['config_json' if task == 'binary' else 'params']
            if saved.status != 'OK' or json.loads(params) != config:
                raise ValueError(f'{choice.model}/{choice.config_id}: search parameters/status mismatch')
            seed = int(manifests[choice.model]['seed'])
            with contextlib.redirect_stdout(io.StringIO()):
                if task == 'binary':
                    seed += fold * 1000 + int(choice.config_id.removeprefix('cfg_'))
                    fitted, val_scores = search.fit_candidate(choice.model, config, train, val, seed)
                    scores = fitted.predict_proba(test.loc[:, CLINICAL_COLUMNS])[:, 1]
                    stagei_scores = (fitted.predict_proba(stagei.loc[:, CLINICAL_COLUMNS])[:, 1]
                                     if stagei is not None else None)
                else:
                    preprocessor, fitted, _ = search.fit_candidate(choice.model, config, train, val, seed + fold, 1)
                    val_scores = search.predict_risk(choice.model, preprocessor, fitted, val)
                    scores = search.predict_risk(choice.model, preprocessor, fitted, test)
                    stagei_scores = (search.predict_risk(choice.model, preprocessor, fitted, stagei)
                                     if stagei is not None else None)
            reproduced = _test_scores(task, val, val_scores)[TEST_METRIC[task]]
            identity = dict(model=choice.model, validation_rank=int(choice.validation_rank),
                            config_id=choice.config_id, fold=fold,
                            val_metric_mean=float(choice.val_metric_mean),
                            saved_val_metric=float(saved[SELECTION_METRIC[task]]),
                            reproduced_val_metric=float(reproduced))
            all_rows.append({**identity, **_test_scores(task, test, scores)})
            if stagei is not None:
                stagei_rows.append({**identity, **_test_scores(task, stagei, stagei_scores)})
        print(f'Top-five test evaluation: {task}/{cohort}, fold {fold} complete', flush=True)
    folds = pd.DataFrame(all_rows)
    check = folds.groupby(['model', 'config_id']).agg(
        expected=('val_metric_mean', 'first'), saved=('saved_val_metric', 'mean'),
        reproduced=('reproduced_val_metric', 'mean')).reset_index()
    if not np.allclose(check.expected, check.saved, rtol=0, atol=1e-12):
        raise ValueError('Ranking does not reproduce current saved validation means')
    tolerance = np.where(check.model.eq('clinical_net'), 1e-4, 1e-7)
    if (abs(check.reproduced - check.saved) > tolerance).any():
        raise ValueError(f'Refitted validation means do not reproduce search results:\n{check}')
    print(f'Max validation mean reproduction difference: {abs(check.reproduced - check.saved).max():.8f}', flush=True)
    return folds, pd.DataFrame(stagei_rows) if stagei_rows else None


def config_means(fold_metrics: pd.DataFrame, task: str) -> pd.DataFrame:
    metrics = ('test_composite', 'test_auc', 'test_norm_auprc') if task == 'binary' else ('test_cindex',)
    if fold_metrics.duplicated(['model', 'config_id', 'fold']).any():
        raise ValueError('Duplicate configuration/fold test results')
    for key, rows in fold_metrics.groupby(['model', 'config_id']):
        if len(rows) != 5 or set(rows.fold) != FOLDS:
            raise ValueError(f'{key}: each configuration needs exactly five test folds')
    aggregation = dict(n_folds=('fold', 'nunique'),
                       n_test_patients_per_fold=('test_n_patients', 'mean'),
                       reproduced_val_metric_mean=('reproduced_val_metric', 'mean'))
    for metric in metrics:
        if not np.isfinite(fold_metrics[metric]).all():
            raise ValueError(f'Nonfinite {metric}')
        aggregation[metric] = (metric, 'mean')
        aggregation[f'{metric}_fold_std'] = (metric, 'std')
    means = (fold_metrics.groupby(['model', 'validation_rank', 'config_id', 'val_metric_mean'], as_index=False)
             .agg(**aggregation).sort_values(['model', 'validation_rank']))
    means['validation_reproduction_delta'] = means.reproduced_val_metric_mean - means.val_metric_mean
    if not means.groupby('model').config_id.nunique().eq(5).all():
        raise ValueError('Every family requires five configuration means')
    return means


def distribution_summary(points, task, models, n_column):
    """Summarize each displayed metric using the same quartiles as the boxes."""
    rows = []
    for metric, _, _ in METRIC_PANELS[task]:
        for model in models:
            selected = points.loc[points.model.eq(model)]
            values = selected[metric].to_numpy(float)
            if len(values) != 5 or not np.isfinite(values).all():
                raise ValueError(f'{model}/{metric}: distribution requires exactly five finite points')
            q1, median, q3 = np.percentile(values, [25, 50, 75], method='linear')
            iqr = q3 - q1
            inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
            rows.append(dict(model=model, metric=metric, **{n_column: len(values)},
                             mean=float(values.mean()), std=float(values.std(ddof=1)),
                             q1=float(q1), median=float(median), q3=float(q3), iqr=float(iqr),
                             minimum=float(values.min()), maximum=float(values.max()),
                             whisker_low=float(inside.min()), whisker_high=float(inside.max())))
    return pd.DataFrame(rows)


def plot_distribution(points, stats, task, models, train_cohort, test_cohort, output, mode, config_counts):
    top5 = mode == 'top5'
    panels = METRIC_PANELS[task]
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 10 if task == 'binary' else 6.8),
                             sharex=True, squeeze=False)
    for ax, (metric, label, color) in zip(axes[:, 0], panels):
        panel_stats = stats.loc[stats.metric.eq(metric)].set_index('model').loc[models].reset_index()
        boxes = []
        for row in panel_stats.itertuples(index=False):
            boxes.append(dict(label=row.model, q1=row.q1, med=row.median, q3=row.q3,
                              whislo=row.whisker_low, whishi=row.whisker_high, fliers=[]))
        rendered = ax.bxp(boxes, positions=np.arange(1, len(models) + 1), widths=.5,
                          patch_artist=True, showfliers=False, manage_ticks=False,
                          medianprops=dict(color='#202020', linewidth=1.5),
                          whiskerprops=dict(color=color), capprops=dict(color=color))
        for box in rendered['boxes']:
            box.set(facecolor=color, edgecolor=color, alpha=.25)
        for position, model in enumerate(models, 1):
            selected = points.loc[points.model.eq(model)].sort_values('validation_rank' if top5 else 'fold')
            values = selected[metric].to_numpy(float)
            ax.scatter(position + np.linspace(-.11, .11, 5), values, color=color,
                       edgecolor='white', linewidth=.6, s=44, zorder=3)
            ax.errorbar(position, values.mean(), yerr=values.std(ddof=1), fmt='D',
                        color='#202020', markersize=5, capsize=4, zorder=4)
        ax.set_xlim(.4, len(models) + .6)
        ax.set_ylabel(label, fontsize=12)
        ax.grid(axis='y', alpha=.2)
        ax.margins(y=.16)
    ax = axes[-1, 0]
    format_family_axis(ax, models, config_counts)
    train = 'Stage I' if train_cohort == 'stageI' else 'all'
    test = 'Stage I' if test_cohort == 'stageI' else 'all'
    title = ('Top 5 configurations: cross-fold mean test distribution' if top5 else
             'Best configuration: per-fold test distribution')
    fig.suptitle(f'{title}\nTrain cohort: {train} | Test cohort: {test}', fontsize=15, y=.985)
    selection = 'mean validation composite' if task == 'binary' else 'mean validation Harrell C-index'
    dot_label = 'Dots: five configurations, each averaged over five test folds' if top5 else 'Dots: five test folds of one fixed configuration per family'
    fig.text(.5, .115, f'Configurations ranked by {selection} across five folds; ties: config ID', ha='center', fontsize=9)
    fig.text(.5, .08, dot_label, ha='center', fontsize=9)
    fig.text(.5, .045, 'Box: Q1 / median / Q3; whiskers: 1.5 × IQR; diamond / error bar: mean ± sample SD; label counts: total configurations run', ha='center', fontsize=9)
    if task == 'binary':
        fig.text(.5, .012, 'Validation composite = 0.4 × AUROC + 0.6 × normalized AUPRC; normalized AUPRC = (AP − prevalence) / (1 − prevalence + 1e−8)', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .16, 1, .93 if task == 'binary' else .90))
    fig.savefig(output, dpi=200, bbox_inches='tight')
    plt.close(fig)


def write_view(out, folds, task, cohort, test_cohort, models, ranking):
    run_audit = configuration_run_audit(out.parent, task, models)
    config_counts = {model: record['n_configs_run'] for model, record in run_audit.items()}
    prefix = 'stageI_' if cohort == 'all' and test_cohort == 'stageI' else ''
    means = config_means(folds, task)
    best = folds.loc[folds.validation_rank.eq(1)].sort_values(['model', 'fold']).copy()
    if best.groupby('model').config_id.nunique().ne(1).any():
        raise ValueError('Best configuration must remain fixed across test folds')
    top_stats = distribution_summary(means, task, models, 'n_configs')
    best_stats = distribution_summary(best, task, models, 'n_folds')
    for frame in (top_stats, best_stats):
        frame['n_configs_run'] = frame.model.map(config_counts)
    chosen = ranking.loc[ranking.validation_rank.eq(1), ['model', 'config_id', 'val_metric_mean']]
    best_stats = best_stats.merge(chosen, on='model', validate='many_to_one', sort=False)
    files = {
        'top5_test_fold_metrics.csv': folds,
        'top5_test_config_means.csv': means,
        'top5_test_metrics_summary.csv': top_stats,
        'best_config_test_fold_metrics.csv': best,
        'best_config_test_metrics_summary.csv': best_stats,
    }
    for name, frame in files.items():
        frame.to_csv(out / (prefix + name), index=False)
    for mode, points, stats, name in (
        ('top5', means, top_stats, 'top5_test_metrics_by_model.png'),
        ('best', best, best_stats, 'best_config_test_metrics_by_model.png'),
    ):
        plot_distribution(points, stats, task, models, cohort, test_cohort, out / (prefix + name), mode, config_counts)
    return dict(train_cohort=cohort, test_cohort=test_cohort,
                config_counts_run=config_counts, configuration_run_audit=run_audit,
                test_metrics=[metric for metric, _, _ in METRIC_PANELS[task]],
                point_counts_are_per_metric=True,
                subset_selection='Same training-cohort validation ranking; no test-subset re-ranking',
                files=[prefix + name for name in files] + [prefix + 'top5_test_metrics_by_model.png',
                                                          prefix + 'best_config_test_metrics_by_model.png'],
                n_top5_fold_rows=len(folds), n_configuration_mean_points=len(means), n_best_config_fold_points=len(best),
                top5_distribution=top_stats.to_dict(orient='records'),
                best_config_distribution=best_stats.to_dict(orient='records'))


def write_manifest(out, task, cohort, run_id, models, views):
    manifest = dict(task=task, cohort=cohort, run_id=run_id, models=models,
                    selection_metric=SELECTION_METRIC[task],
                    test_metrics=[metric for metric, _, _ in METRIC_PANELS[task]],
                    display_panels=[dict(position=index + 1, metric=metric, label=label, color=color)
                                    for index, (metric, label, color) in enumerate(METRIC_PANELS[task])],
                    configuration_selection='Five complete folds; mean validation metric descending; config_id ascending for ties',
                    best_config_selection='One fixed validation-rank-one configuration per family across all five folds',
                    test_used_for_selection=False, top_n=5, n_folds=5,
                    config_counts_run=views[0]['config_counts_run'],
                    config_count_definition='Distinct configuration IDs in recorded search attempts, counted once across folds; not number selected for plotting',
                    binary_composite='0.4 * AUROC + 0.6 * normalized AUPRC' if task == 'binary' else None,
                    normalized_auprc='(average_precision - partition_prevalence) / (1 - partition_prevalence + 1e-8)' if task == 'binary' else None,
                    averaging='Unweighted arithmetic mean across five test folds',
                    sd_ddof=1, quartiles='25th, 50th and 75th percentiles; linear interpolation',
                    whiskers='Most extreme observed values within Q1 - 1.5*IQR and Q3 + 1.5*IQR; all points displayed',
                    validation_mean_reproduction_tolerance=dict(clinical_net=1e-4, other_families=1e-7),
                    ranking_file='top5_validation_configs.csv', views=views)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, choices=sorted(SELECTION_METRIC))
    parser.add_argument('--cohort', required=True, choices=['all', 'stageI'])
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--require-models', nargs='*', default=[])
    parser.add_argument('--plots-only', action='store_true',
                        help='Reuse saved top-five test-fold scores after validating current configuration rankings')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('--run-id must be one directory name')
    run_dir = args.output_root / args.task / args.cohort / args.run_id
    models = load_models(run_dir, args.task, args.cohort, args.run_id, args.require_models)
    ranking = top5_validation_configs(run_dir, args.task, models)
    best_order = ranking.loc[ranking.validation_rank.eq(1)].sort_values(
        ['val_metric_mean', 'model'], ascending=[False, True])
    models = best_order.model.tolist()
    if args.plots_only:
        folds, stagei_folds = load_saved_top5_test_metrics(run_dir, args.task, args.cohort, ranking)
    else:
        folds, stagei_folds = refit_top5_test_metrics(run_dir, args.task, args.cohort, ranking)
    out = run_dir / 'summaries'
    out.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(out / 'top5_validation_configs.csv', index=False)
    views = [write_view(out, folds, args.task, args.cohort, args.cohort, models, ranking)]
    if stagei_folds is not None:
        views.append(write_view(out, stagei_folds, args.task, args.cohort, 'stageI', models, ranking))
    write_manifest(out, args.task, args.cohort, args.run_id, models, views)
    for name in LEGACY_FILES:
        (out / name).unlink(missing_ok=True)
    print(f'Saved {out}', flush=True)
    print(best_order[['model', 'config_id', 'val_metric_mean']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
