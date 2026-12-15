#!/usr/bin/env python3
"""
This script loops through model hyperparameter search of 5 supervised learning models: 
linear CoxPH regression, Survival SVM, Random Survival Forest, xgboost, and neural network

This script assumes existence of clinical data spreadsheet and train/val/test split. Data loading details are included in clinical_only_data.py
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import tempfile
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw
from sksurv.svm import FastSurvivalSVM
from sksurv.util import Surv
from xgboost import XGBRegressor

from clinical_only_data import (
    CLINICAL_COLUMNS,
    DEFAULT_CLINICAL_CSV,
    build_preprocessor,
    load_clinical_data,
    load_fold,
)

#Please define your own root dirs of project and desired output
PROJECT_ROOT = xxx
DEFAULT_OUTPUT_ROOT = xxx
MODEL_NAMES = ('cox', 'survival_svm', 'rsf', 'xgboost_cox', 'clinical_net')


##########################################
## Hyperparameter grid setup
##########################################
def _unique_configs(configs: list[dict]) -> list[dict]:
    """Keep the original configurations first and avoid repeated grid points."""
    seen = set()
    result = []
    for config in configs:
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            seen.add(key)
            result.append(config)
    return result


def grid(model: str) -> list[dict]:
    """Evaluate the expanded grid while retaining the original config IDs."""
    if model == 'cox':
        original = [dict(alpha=alpha, ties='efron') for alpha in (.01, .1, 1.)]
        expanded = [dict(alpha=alpha, ties=ties)
                    for alpha in (.0001, .001, .01, .1, 1., 10., 100.)
                    for ties in ('efron', 'breslow')]
        return _unique_configs(original + expanded)
    if model == 'survival_svm':
        original = [dict(alpha=alpha) for alpha in (.1, 1., 10.)]
        expanded = [dict(alpha=alpha) if ratio == 1.0
                    else dict(alpha=alpha, rank_ratio=ratio)
                    for alpha in (.001, .01, .1, 1., 10., 100.)
                    for ratio in (1.0, .5)]
        return _unique_configs(original + expanded)
    if model == 'rsf':
        original = [dict(n_estimators=trees, min_samples_leaf=leaf)
                    for trees in (200, 400) for leaf in (5, 15)]
        expanded = []
        for trees, leaf, features, depth in itertools.product(
                (100, 200, 400), (3, 5, 15), ('sqrt', .5, 1.0), (None, 10)):
            config = dict(n_estimators=trees, min_samples_leaf=leaf)
            if features != 'sqrt':
                config['max_features'] = features
            if depth is not None:
                config['max_depth'] = depth
            expanded.append(config)
        return _unique_configs(original + expanded)
    if model == 'xgboost_cox':
        original = [dict(n_estimators=trees, max_depth=depth, learning_rate=.05,
                         subsample=.8, colsample_bytree=.8)
                    for trees in (100, 250) for depth in (2, 3)]
        expanded = [dict(n_estimators=trees, max_depth=depth, learning_rate=lr,
                         subsample=subsample, colsample_bytree=columns)
                    for trees, depth, lr, subsample, columns in itertools.product(
                        (50, 100, 250, 500), (1, 2, 3), (.01, .05, .1),
                        (.8, 1.0), (.8, 1.0))]
        return _unique_configs(original + expanded)
    if model == 'clinical_net':
        original = [dict(hidden_dim=64, dropout=dropout, lr=lr, weight_decay=1e-4,
                         max_epochs=150, patience=20)
                    for dropout in (.1, .25) for lr in (1e-3, 3e-4)]
        expanded = [dict(hidden_dim=64, dropout=dropout, lr=lr,
                         weight_decay=decay, max_epochs=150, patience=20)
                    for dropout, lr, decay in itertools.product(
                        (0.0, .1, .25, .4), (1e-4, 3e-4, 1e-3, 3e-3), (0.0, 1e-4))]
        return _unique_configs(original + expanded)
    raise ValueError(f'Unknown model: {model}')




##########################################
## Algorithm-specific helper functions
##########################################
def survival_target(frame: pd.DataFrame) -> np.ndarray:
    return Surv.from_arrays(event=frame['rec_label'].to_numpy(bool),
                            time=frame['RFS'].to_numpy(float))


def signed_time(frame: pd.DataFrame) -> np.ndarray:
    """XGBoost survival:cox uses negative follow-up for censored patients."""
    time_values = frame['RFS'].to_numpy(float)
    event = frame['rec_label'].to_numpy(bool)
    if np.any(time_values <= 0):
        raise ValueError('XGBoost Cox requires strictly positive RFS')
    return np.where(event, time_values, -time_values)


def efron_cox_loss(risk, time_tensor, event_tensor):
    """Full-training-set Cox partial likelihood with Efron tie handling."""
    import torch

    risk = risk.reshape(-1)
    times = time_tensor.reshape(-1)
    events = event_tensor.reshape(-1).bool()
    if not bool(events.any()):
        raise ValueError('At least one recurrence event is required')
    order = torch.argsort(times, descending=True)
    times, risk, events = times[order], risk[order], events[order]
    _, inverse = torch.unique_consecutive(times, return_inverse=True)
    n_groups = int(inverse.max().item()) + 1
    maximum = risk.max()
    exp_risk = torch.exp(risk - maximum)
    event_float = events.to(risk.dtype)
    group_risk = torch.zeros(n_groups, dtype=risk.dtype, device=risk.device).scatter_add(
        0, inverse, exp_risk)
    event_risk = torch.zeros_like(group_risk).scatter_add(
        0, inverse, exp_risk * event_float)
    event_log_risk = torch.zeros_like(group_risk).scatter_add(
        0, inverse, risk * event_float)
    event_count = torch.zeros_like(group_risk).scatter_add(0, inverse, event_float)
    # In descending-time order, the cumulative group sum is the risk-set sum.
    risk_set = torch.cumsum(group_risk, dim=0)
    offsets = torch.arange(int(event_count.max().item()), device=risk.device)
    fractions = offsets[None, :] / event_count.clamp_min(1)[:, None]
    denominators = risk_set[:, None] - fractions * event_risk[:, None]
    active = offsets[None, :] < event_count[:, None]
    log_denominators = maximum + torch.log(denominators.clamp_min(1e-30))
    log_likelihood = event_log_risk.sum() - torch.where(
        active, log_denominators, torch.zeros_like(log_denominators)).sum()
    return -log_likelihood / event_count.sum()



##########################################
## Setup train, evaluate, and predict functions
##########################################
def train_clinical_net(X_train, train, X_val, val, config, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    hidden = int(config['hidden_dim'])
    model = nn.Sequential(nn.Linear(X_train.shape[1], hidden), nn.ReLU(),
                          nn.Dropout(float(config['dropout'])),
                          nn.Linear(hidden, 1, bias=False))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'],
                                 weight_decay=config['weight_decay'])
    x_train = torch.as_tensor(X_train, dtype=torch.float32)
    x_val = torch.as_tensor(X_val, dtype=torch.float32)
    t_train = torch.as_tensor(train['RFS'].to_numpy(float), dtype=torch.float32)
    e_train = torch.as_tensor(train['rec_label'].to_numpy(int), dtype=torch.bool)
    t_val = val['RFS'].to_numpy(float)
    e_val = val['rec_label'].to_numpy(bool)
    history = []
    best_score, best_state, no_improvement = -math.inf, None, 0
    for epoch in range(1, int(config['max_epochs']) + 1):
        model.train()
        optimizer.zero_grad()
        loss = efron_cox_loss(model(x_train), t_train, e_train)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite Cox loss at epoch {epoch}')
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_risk = model(x_val).reshape(-1).numpy()
        score = concordance_index_censored(e_val, t_val, val_risk)[0]
        history.append(dict(epoch=epoch, train_efron_loss=float(loss.item()),
                            val_cindex=float(score)))
        print(f'epoch={epoch} train_loss={loss.item():.6f} val_cindex={score:.6f}')
        if np.isfinite(score) and score > best_score + 1e-6:
            best_score = float(score)
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1
        if no_improvement >= int(config['patience']):
            break
    if best_state is None:
        raise ValueError('Clinical net never produced a finite validation C-index')
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history)


def fit_candidate(model_name, config, train, val, seed, n_jobs):
    preprocessor = build_preprocessor()
    X_train = np.asarray(preprocessor.fit_transform(train.loc[:, CLINICAL_COLUMNS]), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(val.loc[:, CLINICAL_COLUMNS]), dtype=np.float32)
    y_train = survival_target(train)
    history = None
    if model_name == 'cox':
        estimator = CoxPHSurvivalAnalysis(alpha=config['alpha'], ties=config['ties'])
        estimator.fit(X_train, y_train)
    elif model_name == 'survival_svm':
        estimator = FastSurvivalSVM(**config, random_state=seed)
        estimator.fit(X_train, y_train)
    elif model_name == 'rsf':
        estimator = RandomSurvivalForest(**config, random_state=seed, n_jobs=n_jobs)
        estimator.fit(X_train, y_train)
    elif model_name == 'xgboost_cox':
        estimator = XGBRegressor(objective='survival:cox', tree_method='hist',
                                 random_state=seed, n_jobs=n_jobs, **config)
        estimator.fit(X_train, signed_time(train), verbose=False)
    elif model_name == 'clinical_net':
        estimator, history = train_clinical_net(X_train, train, X_val, val, config, seed)
    else:
        raise ValueError(model_name)
    return preprocessor, estimator, history


def predict_risk(model_name, preprocessor, estimator, frame):
    X = np.asarray(preprocessor.transform(frame.loc[:, CLINICAL_COLUMNS]), dtype=np.float32)
    if model_name == 'clinical_net':
        import torch
        estimator.eval()
        with torch.no_grad():
            scores = estimator(torch.as_tensor(X, dtype=torch.float32)).reshape(-1).numpy()
    else:
        scores = np.asarray(estimator.predict(X), dtype=float).reshape(-1)
    if len(scores) != len(frame) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid risk predictions for {model_name}')
    return scores.astype(float)


def evaluate(train, evaluation, risks, prefix):
    y_train, y_eval = survival_target(train), survival_target(evaluation)
    events = evaluation['rec_label'].to_numpy(bool)
    times = evaluation['RFS'].to_numpy(float)
    result = {f'{prefix}_cindex': float(concordance_index_censored(events, times, risks)[0])}
    # A fold-defined truncation prevents extrapolating censoring weights beyond
    # the training follow-up support. All models in the fold use the same tau.
    tau = float(np.quantile(train['RFS'].to_numpy(float), .90))
    tau = min(tau, float(np.nextafter(train['RFS'].max(), -math.inf)))
    result[f'{prefix}_uno_tau'] = tau
    try:
        result[f'{prefix}_uno_cindex'] = float(
            concordance_index_ipcw(y_train, y_eval, risks, tau=tau)[0])
        result[f'{prefix}_uno_error'] = None
    except (ValueError, ZeroDivisionError) as exc:
        result[f'{prefix}_uno_cindex'] = math.nan
        result[f'{prefix}_uno_error'] = str(exc)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', choices=['all', 'stageI'], required=True)
    p.add_argument('--model', choices=MODEL_NAMES, required=True)
    p.add_argument('--run-id', default='clinical_only_v1')
    p.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument('--clinical-csv', type=Path, default=DEFAULT_CLINICAL_CSV)
    p.add_argument('--split-root', type=Path, default=None)
    p.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    p.add_argument('--max-configs', type=int, default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-jobs', type=int, default=2)
    return p


def main():
    args = parser().parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        raise ValueError('--run-id must be a single directory name')
    if not args.folds or len(set(args.folds)) != len(args.folds) or any(f not in range(5) for f in args.folds):
        raise ValueError('--folds must be unique integers in 0..4')
    if args.max_configs is not None and args.max_configs <= 0:
        raise ValueError('--max-configs must be positive')
    if args.n_jobs < 1:
        raise ValueError('--n-jobs must be positive')
    configurations = grid(args.model)
    if args.max_configs is not None:
        configurations = configurations[:args.max_configs]
    source = load_clinical_data(path=args.clinical_csv)
    splits = {fold: load_fold(args.cohort, fold, source, split_root=args.split_root) for fold in args.folds}
    test_ids = [patient for parts in splits.values() for patient in parts['test'].index]
    if len(test_ids) != len(set(test_ids)):
        raise ValueError('Held-out test patients overlap between folds')
    if set(args.folds) == set(range(5)):
        expected = source.index if args.cohort == 'all' else source.index[source.StageI.eq(1)]
        if set(test_ids) != set(expected):
            raise ValueError('Five-fold held-out test splits do not cover the cohort')
    output = args.output_root / 'rfs' / args.cohort / args.run_id / args.model
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(task='rfs', cohort=args.cohort, run_id=args.run_id,
                    model=args.model, clinical_csv=str(args.clinical_csv),
                    split_root=str(args.split_root) if args.split_root else 'default CLAM_csv root',
                    features=list(CLINICAL_COLUMNS), folds=args.folds,
                    configurations=configurations, seed=args.seed,
                    selection='Deferred to cross-fold ranking of the validation metrics',
                    survival_target='RFS in years, rec_label=1 event, 0 right-censored',
                    risk_direction='Higher score means greater recurrence hazard')
    manifest = output / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError(f'Refusing to overwrite a different run: {manifest}')
    manifest.write_text(json.dumps(metadata, indent=2) + '\n')
    search_rows = []
    for fold, parts in splits.items():
        train, val = parts['train'], parts['val']
        search_folder = output / 'search' / f'fold_{fold}'
        search_folder.mkdir(parents=True, exist_ok=True)
        successful = 0
        for number, config in enumerate(configurations):
            config_id = f'cfg_{number:03d}'
            started = time.monotonic()
            log_path = search_folder / f'{config_id}.log'
            result = dict(fold=fold, config_id=config_id, model=args.model,
                          params=json.dumps(config, sort_keys=True),
                          status='FAILED', train_seconds=math.nan,
                          val_cindex=math.nan, val_uno_cindex=math.nan,
                          error=None)
            with log_path.open('w') as log, redirect_stdout(log), redirect_stderr(log):
                print(f'fold={fold} config_id={config_id} params={config}')
                try:
                    pre, fitted, history = fit_candidate(
                        args.model, config, train, val, args.seed + fold, args.n_jobs)
                    val_risk = predict_risk(args.model, pre, fitted, val)
                    metrics = evaluate(train, val, val_risk, 'val')
                    result.update(metrics)
                    result['status'] = 'OK'
                    if history is not None:
                        history.to_csv(search_folder / f'{config_id}_history.csv', index=False)
                    print(f"val_cindex={metrics['val_cindex']:.6f}")
                except Exception as exc:
                    result['error'] = str(exc)
                    traceback.print_exc()
            result['train_seconds'] = time.monotonic() - started
            (search_folder / f'{config_id}.json').write_text(json.dumps(result, indent=2) + '\n')
            search_rows.append(result)
            if result['status'] == 'OK' and np.isfinite(result['val_cindex']):
                successful += 1
        if not successful:
            raise RuntimeError(f'All {args.model} configurations failed in fold {fold}; see {search_folder}')
        print(f'{args.model} {args.cohort} fold {fold}: {successful}/{len(configurations)} valid configurations',
              flush=True)
    csv_path = output / 'search_config_fold_metrics.csv'
    with tempfile.TemporaryDirectory(prefix='.search_metrics_', dir=output) as temp:
        staged_csv = Path(temp) / csv_path.name
        pd.DataFrame(search_rows).to_csv(staged_csv, index=False)
        staged_csv.replace(csv_path)
    print(f'Saved validation search records: {csv_path}')


if __name__ == '__main__':
    main()
