"""Annual expanding continuous heads with fixed closed passive-paper pools."""
import numpy as np
import pandas as pd
from c108_models import bin_features, target_ticks, fit_integer
from c108_spec import NAMES, MIN_TRAIN, STAGES, MIN_LEAF, heads


def selected_samples(samples, name, cutoff, head=None):
    if samples.empty:
        return samples.copy()
    frame = samples.copy()
    frame['signal_time'] = pd.to_datetime(frame.signal_time)
    frame['label_end'] = pd.to_datetime(frame.label_end)
    selected = frame[(frame.centre_id == name)&frame.defined.astype(bool)&frame.label_end.notna()
        &(frame.label_end < cutoff)&(frame.signal_time >= pd.Timestamp('2014-01-01'))]
    order = ['signal_time', 'ticker', 'paper_id', 'node_time'] if head == 'continuation' else [
        'signal_time', 'ticker', 'centre_id']
    selected = selected.sort_values(order, kind='stable').reset_index(drop=True)
    if selected.sample_id.duplicated().any():
        raise ValueError('Duplicate C108 observation ID')
    return selected


def head_arrays(selected, head):
    width = 12 if head == 'continuation' else 8
    features = selected[[f'x{i}' for i in range(width)]].to_numpy(dtype=float)
    if head == 'scaled':
        features = np.column_stack((features, selected.a, selected.fee_scaled))
    column = dict(scaled='scaled', exc='y_exc', fresh='y_exc', nominal='N',
                  duration='D', continuation='y_cont')[head]
    targets = selected[column].to_numpy(dtype=float)
    return features, targets, 'CONT' if head == 'continuation' else 'M1' if head == 'scaled' else 'BASE'


def fit_year(samples, name, year, head):
    if name not in NAMES or head not in ('scaled', 'exc', 'nominal', 'duration', 'fresh', 'continuation'):
        raise ValueError('Unknown C108 head')
    cutoff = pd.Timestamp(year=int(year), month=1, day=1)
    selected = selected_samples(samples, name, cutoff, head)
    result = dict(valid=False, reason='cold_train', cutoff=cutoff, year=int(year), head=head,
        fit_id=f'{name}:{year}:{head}', selected_ids=selected.sample_id.tolist() if len(selected) else [],
        label_ends=selected.label_end.tolist() if len(selected) else [], model=None, n=len(selected))
    if not len(selected):
        return result
    features, targets, kind = head_arrays(selected, head)
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        result['reason'] = 'nonfinite_selected_train'
        return result
    if len(selected) < MIN_TRAIN:
        return result
    bins = bin_features(features, kind)
    ticks = target_ticks(targets, delta=1e-6 if head == 'duration' else 1e-8)
    result['model'] = fit_integer(bins, ticks, stages=STAGES, min_leaf=MIN_LEAF)
    columns = [key for key in selected if key not in ('peer_details', 'peer_ids')]
    training = selected[columns].copy()
    for i in range(bins.shape[1]):
        training[f'x{i}'] = features[:, i]
        training[f'b{i}'] = bins[:, i]
    training['target_ticks'] = [str(x) for x in ticks]
    result.update(valid=True, reason='ok', training=training, feature_kind=kind)
    return result


def annual(samples, name, nodes=None, years=None, ablation=False):
    if years is None:
        dates = pd.to_datetime(samples.signal_time) if len(samples) else pd.DatetimeIndex([])
        years = sorted(set(int(x) for x in dates.dt.year if x >= 2015)) if len(dates) else []
    result = {}
    for year in years:
        result[int(year)] = {head: fit_year(nodes if head == 'continuation' else samples,
            name, int(year), head) for head in heads(name, ablation)}
        if name.endswith('-2'):
            a, b = result[int(year)]['nominal'], result[int(year)]['duration']
            if a['selected_ids'] != b['selected_ids']:
                raise ValueError('M2 heads must have the same closed paper pool/order')
    return result
