#!/usr/bin/env python3
"""
This script builds helper functions to load in clinical data as well as train/val/test split readily generated, to serve supervised model fitting in rfs_hparam_search.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


PROJECT_ROOT = xxx
DEFAULT_CLINICAL_CSV = xxx
DEFAULT_SPLIT_ROOT = xxx


CLINICAL_COLUMNS = (
    'age',
    'gender',
    'fam hist of MM',
    'Stage IB',
    'Stage IIA',
    'Stage IIB',
    'Stage IIC',
    'StageIII',
    'thickness',
    'ulceration',
    'SSM',
    'Nodular',
    'Acral',
    'NOS',
)
CONTINUOUS_CLINICAL_COLUMNS = ('age', 'thickness')
SPLIT_NAMES = ('train', 'val', 'test')
SPLIT_ENCODER = 'TITAN'


def load_clinical_data(
    path: str | Path = DEFAULT_CLINICAL_CSV,
    feature_columns: Sequence[str] = CLINICAL_COLUMNS,
) -> pd.DataFrame:
    """Return unique patients, baseline predictors, and binary/survival targets.

    The returned frame is indexed by string ``patient_id`` and includes
    ``rec_label`` (recurrence event), ``RFS`` (years), and ``StageI`` (cohort
    membership) alongside the chosen predictors. These last three columns are
    targets or metadata and must never be passed into the feature matrix.
    """
    features = tuple(feature_columns)
    if not features or len(set(features)) != len(features):
        raise ValueError('feature_columns must be a nonempty, distinct sequence')
    forbidden = {'patient_id', 'rec_label', 'RFS', 'death_label', 'OS',
                 'secondprim', 'pre2013'}
    if forbidden.intersection(features):
        raise ValueError(f'Non-baseline or outcome column requested as a feature: '
                         f'{sorted(forbidden.intersection(features))}')

    source = Path(path)
    frame = pd.read_csv(source, dtype={'patient_id': str})
    required = {'patient_id', 'rec_label', 'RFS', 'StageI', *features}
    absent = required.difference(frame.columns)
    if absent:
        raise ValueError(f'Missing required columns in {source}: {sorted(absent)}')
    frame['patient_id'] = frame['patient_id'].str.strip()
    if frame.patient_id.isna().any() or frame.patient_id.eq('').any():
        raise ValueError(f'Missing or empty patient_id in {source}')
    if frame.patient_id.duplicated().any():
        repeats = frame.loc[frame.patient_id.duplicated(), 'patient_id'].head(5).tolist()
        raise ValueError(f'Duplicate patient_id in {source}: {repeats}')

    columns = list(dict.fromkeys((*features, 'rec_label', 'RFS', 'StageI')))
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f'Missing or non-finite predictor/target in {source}')
    for column in ('rec_label', 'StageI'):
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f'{column} must contain only 0/1')
        frame[column] = frame[column].astype(int)
    if not frame.RFS.gt(0).all():
        raise ValueError('RFS must be strictly positive, in years')

    return frame.set_index('patient_id', verify_integrity=True).loc[:, columns]


def load_fold(
    cohort: str,
    fold: int,
    frame: pd.DataFrame,
    split_root: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load one existing CLAM fold and return ordered train/val/test frames.

    ``split_root`` points to the directory containing ``all`` and ``stageI``;
    it defaults to ``WSI_images/csv/CLAM_csv``. No random split is generated.
    """
    cohort_key = str(cohort).lower()
    if cohort_key not in {'all', 'stagei'}:
        raise ValueError(f'cohort must be all or stageI, received {cohort!r}')
    if not isinstance(fold, (int, np.integer)) or not 0 <= fold < 5:
        raise ValueError(f'fold must be an integer from 0 through 4: {fold!r}')
    if frame.index.name != 'patient_id' or frame.index.has_duplicates:
        raise ValueError('frame must be indexed by unique patient_id values')
    if 'StageI' not in frame.columns:
        raise ValueError('frame must include StageI cohort membership')
    cohort_dir = 'all' if cohort_key == 'all' else 'stageI'
    root = DEFAULT_SPLIT_ROOT if split_root is None else Path(split_root)
    path = root / cohort_dir / 'split' / SPLIT_ENCODER / f'splits_{fold}.csv'
    assignment = pd.read_csv(path, dtype=str)
    missing_columns = set(SPLIT_NAMES).difference(assignment.columns)
    if missing_columns:
        raise ValueError(f'Missing split columns in {path}: {sorted(missing_columns)}')
    suffix = '_' + SPLIT_ENCODER
    id_lists: dict[str, list[str]] = {}
    for split_name in SPLIT_NAMES:
        bags = assignment[split_name].dropna().str.strip().tolist()
        if any(not bag or not bag.endswith(suffix) for bag in bags):
            raise ValueError(f'Invalid {SPLIT_ENCODER} bag ID in {path}/{split_name}')
        patients = [bag.removesuffix(suffix) for bag in bags]
        if any(not patient for patient in patients) or len(patients) != len(set(patients)):
            raise ValueError(f'Empty or duplicate patient ID in {path}/{split_name}')
        id_lists[split_name] = patients

    sets = {name: set(ids) for name, ids in id_lists.items()}
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        overlap = sets[left].intersection(sets[right])
        if overlap:
            raise ValueError(f'Patient overlap between {left} and {right} in {path}: '
                             f'{sorted(overlap)[:5]}')
    cohort_ids = set(frame.index) if cohort_key == 'all' else set(frame.index[frame.StageI.eq(1)])
    observed = set.union(*(sets[name] for name in SPLIT_NAMES))
    if observed != cohort_ids:
        raise ValueError(f'{path} does not partition the requested clinical cohort: '
                         f'{len(cohort_ids - observed)} missing, '
                         f'{len(observed - cohort_ids)} extra patient IDs')
    if any(not sets[name] for name in SPLIT_NAMES):
        raise ValueError(f'Empty train, val, or test split in {path}')
    return {name: frame.loc[id_lists[name]].copy() for name in SPLIT_NAMES}


def validate_five_fold_splits(
    cohort: str,
    frame: pd.DataFrame,
    split_root: str | Path | None = None,
) -> list[dict[str, pd.DataFrame]]:
    """Check every fold and require one held-out test membership per patient."""
    folds = [load_fold(cohort, fold, frame, split_root) for fold in range(5)]
    test_ids = [patient for splits in folds for patient in splits['test'].index]
    expected = set(frame.index) if str(cohort).lower() == 'all' else set(frame.index[frame.StageI.eq(1)])
    if len(test_ids) != len(expected) or set(test_ids) != expected:
        raise ValueError('Five test folds must contain each cohort patient exactly once')
    return folds


class CLAMClinicalPreprocessor(TransformerMixin, BaseEstimator):
    """Scale age/thickness with the CLAM training-fold sample SD (ddof=1).

    Unlike a ColumnTransformer that groups continuous columns first, this
    transformer preserves the original 14-column order exactly. The remaining
    clinical flags pass through unchanged, including any stage-specific
    constants; individual estimators may use a variance filter or penalty.
    """

    def __init__(self, feature_columns: Sequence[str] = CLINICAL_COLUMNS):
        self.feature_columns = feature_columns

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('CLAMClinicalPreprocessor expects a pandas DataFrame')
        columns = tuple(self.feature_columns)
        if len(set(columns)) != len(columns) or not columns:
            raise ValueError('feature_columns must be distinct and nonempty')
        missing = set(columns).difference(X.columns)
        if missing:
            raise ValueError(f'Missing clinical feature columns: {sorted(missing)}')
        matrix = X.loc[:, columns].to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError('Training clinical features contain missing/non-finite values')
        self.columns_ = columns
        self.n_features_in_ = len(columns)
        self.feature_names_in_ = np.asarray(columns, dtype=object)
        self.continuous_stats_ = {}
        for column in CONTINUOUS_CLINICAL_COLUMNS:
            if column in columns:
                mean = float(X[column].mean())
                std = float(X[column].std(ddof=1))
                if not np.isfinite(std) or std <= 0:
                    raise ValueError(f'Cannot standardize {column}: training SD={std}')
                self.continuous_stats_[column] = (mean, std)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, 'columns_'):
            raise ValueError('Fit the clinical preprocessor on training patients first')
        if not isinstance(X, pd.DataFrame):
            raise TypeError('CLAMClinicalPreprocessor expects a pandas DataFrame')
        missing = set(self.columns_).difference(X.columns)
        if missing:
            raise ValueError(f'Missing clinical feature columns: {sorted(missing)}')
        output = X.loc[:, self.columns_].to_numpy(dtype=float, copy=True)
        if not np.isfinite(output).all():
            raise ValueError('Clinical features contain missing/non-finite values')
        for column, (mean, std) in self.continuous_stats_.items():
            output[:, self.columns_.index(column)] = (output[:, self.columns_.index(column)] - mean) / std
        return output

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if not hasattr(self, 'columns_'):
            raise ValueError('Fit the clinical preprocessor first')
        return np.asarray(self.columns_, dtype=object)


def build_preprocessor(feature_columns: Sequence[str] = CLINICAL_COLUMNS) -> CLAMClinicalPreprocessor:
    """Return an unfitted, order-preserving preprocessing step."""
    return CLAMClinicalPreprocessor(feature_columns=feature_columns)
