"""Pure annual expanding selection; no market loading, no silent dropna."""
import numpy as np
import pandas as pd
from c107_models import bin_features, target_ticks, fit_integer
from c107_spec import NAMES, MIN_TRAIN, CLASS_MIN, STAGES, MIN_LEAF


def selected_samples(samples, name, cutoff):
    frame = samples.copy()
    frame['signal_time'] = pd.to_datetime(frame.signal_time)
    frame['label_end'] = pd.to_datetime(frame.label_end)
    selected = frame[(frame.centre_id == name)&frame.defined.astype(bool)&frame.label_end.notna()
        &(frame.label_end < cutoff)&(frame.signal_time >= pd.Timestamp('2014-01-01'))]
    selected = selected.sort_values(['signal_time', 'ticker', 'centre_id'], kind='stable').reset_index(drop=True)
    if selected.sample_id.duplicated().any() or selected.duplicated(['signal_time', 'ticker', 'centre_id']).any():
        raise ValueError('Duplicate C107 annual observation ID')
    return selected


def fit_year(samples, name, year):
    if name not in NAMES:
        raise ValueError('Unknown C107 model')
    cutoff = pd.Timestamp(year=int(year), month=1, day=1)
    selected = selected_samples(samples, name, cutoff)
    result = dict(valid=False, reason='cold_train', cutoff=cutoff, year=int(year),
        fit_id=name+':'+str(year), selected_ids=selected.sample_id.tolist(),
        label_ends=selected.label_end.tolist(), model=None, n=len(selected),
        positive_count=0, negative_count=0)
    features = selected[[f'x{i}' for i in range(8)]].to_numpy(dtype=float)
    targets = selected.y_exc.to_numpy(dtype=float)
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        result['reason'] = 'nonfinite_selected_train'
        return result
    result['positive_count'] = int((targets > 0).sum())
    result['negative_count'] = int((targets <= 0).sum())
    if len(selected) < MIN_TRAIN:
        return result
    binary = name.endswith('-2')
    if binary and min(result['positive_count'], result['negative_count']) < CLASS_MIN:
        result['reason'] = 'cold_class'
        return result
    bins = bin_features(features)
    ticks = target_ticks(targets, binary=binary)
    result['model'] = fit_integer(bins, ticks, stages=STAGES, min_leaf=MIN_LEAF)
    result.update(valid=True, reason='ok')
    training = selected.copy()
    for i in range(8):
        training[f'b{i}'] = bins[:, i]
    training['target_ticks'] = [str(x) for x in ticks]
    result['training'] = training
    return result
