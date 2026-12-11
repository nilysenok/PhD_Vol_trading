"""Saved C109 closed-pool/phase/model audit without training or split search."""
import json
import numbers
import numpy as np
import pandas as pd
from c107_saved_models import decimal
from c109_spec import GROUPS, parameter_for
from c109_ids import snapshot_id
from c109_models import target_ticks, bin_features, integer
from c109_saved_arithmetic import verify_tree, verify_ridge


def grouped(frame):
    return frame.groupby(['model_id', 'head'], sort=False, dropna=False).indices if len(frame) else {}


def subset(frame, indices, key):
    return frame.iloc[indices.get(key, np.array([], dtype=int))]


def pool(paper, name, cutoff, group, ablation):
    chosen = paper[(paper.centre_id == name)&paper.defined.astype(bool)&(paper.status == 'closed')
        &(pd.to_datetime(paper.label_end) < cutoff)
        &(pd.to_datetime(paper.signal_time) >= pd.Timestamp('2014-01-01'))]
    if name.endswith('-3') and not ablation:
        chosen = chosen[~chosen.ticker.isin(GROUPS[group])]
    return chosen.sort_values(['signal_time', 'ticker', 'centre_id'], kind='stable')


def targets_and_state(chosen, name):
    x = chosen[[f'x{i}' for i in range(8)]].to_numpy(dtype=float, na_value=np.nan)
    y = chosen.y_exc.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(x).all() and np.isfinite(y).all()
    if name.endswith('-2'):
        valid = valid and all(isinstance(z, numbers.Integral) and
            not isinstance(z, (bool, np.bool_)) for z in chosen.U.tolist())
    if not valid:
        return 'invalid_selected', {}
    targets = {'return': target_ticks(y)}
    if name.endswith('-2'):
        targets['utility'] = [1000000*int(z) for z in chosen.U]
    return ('valid' if len(chosen) >= 1000 else 'cold_train'), targets


def selected_values(stored, chosen, bundle, head, targets, weights, buckets):
    if stored.sample_id.tolist() != chosen.sample_id.tolist():
        raise ValueError('Selected phase/head pool omitted/reordered closed samples')
    if not np.array_equal(stored.selected_order.to_numpy(), np.arange(len(chosen))):
        raise ValueError('Selected phase/head order is incomplete')
    for column in ('model_id', 'fit_id', 'name', 'year', 'fit_cutoff', 'group'):
        wanted = bundle[column]
        if wanted is None:
            matches = stored[column].isna().all()
        else:
            matches = stored[column].eq(wanted).all()
        if not matches:
            raise ValueError('Selected phase metadata differs: '+column)
    for column in ('signal_time', 'ticker', 'centre_id', 'label_end', 'y_exc', 'U', *[f'x{i}' for i in range(8)]):
        pd.testing.assert_series_equal(stored[column].reset_index(drop=True),
            chosen[column].reset_index(drop=True), check_dtype=False, check_names=False)
    expected_ticks = targets.get(head, [None]*len(chosen))
    for column, expected in (('target_ticks', expected_ticks), ('weight', weights), ('age_bucket', buckets)):
        for value, wanted in zip(stored[column], expected):
            if (wanted is None and pd.notna(value)) or (wanted is not None and decimal(value) != wanted):
                raise ValueError('Saved selected '+column+' differs from causal phase')
    x = chosen[[f'x{i}' for i in range(8)]].to_numpy(dtype=float, na_value=np.nan)
    finite, bins = np.isfinite(x).all(axis=1), np.full(x.shape, -1, np.int16)
    bins[finite] = bin_features(x[finite])
    actual = stored[[f'b{i}' for i in range(8)]].to_numpy()
    if any(not isinstance(z, numbers.Integral) for z in actual.flat) or not np.array_equal(actual, bins):
        raise ValueError('Selected bins differ from fixed feature edges')
    return bins


def phase(row, chosen, name, parameter, ablation, tables, indices, observed):
    cutoff, group = pd.Timestamp(row.fit_cutoff), None if pd.isna(row.group) else integer(row.group)
    heads = ('return', 'utility') if name.endswith('-2') else ('return',)
    if row.fit_id != f'{name}:{cutoff.isoformat()}:{group}':
        raise ValueError('Human-readable fit identity changed')
    if pd.isna(observed):
        chosen, reason, targets = chosen.iloc[:0], 'not_requested', {}
    else:
        reason, targets = targets_and_state(chosen, name)
    if (row.reason != reason or bool(row.valid) != (reason == 'valid') or integer(row.n) != len(chosen)
            or pd.Timestamp(row.request_time) != observed and not (pd.isna(row.request_time) and pd.isna(observed))):
        raise ValueError('Fit state/request time differs from cold-only schedule')
    weights, buckets = [None]*len(chosen), [None]*len(chosen)
    if reason == 'valid':
        weights = [1]*len(chosen)
        if name.endswith('-1') and not ablation:
            buckets = [int((cutoff-pd.Timestamp(t).normalize()).days)//parameter for t in chosen.signal_time]
            maximum = max(buckets)
            weights = [2**(maximum-x) for x in buckets]
    bundle = dict(name=name, year=cutoff.year, fit_cutoff=cutoff, group=group, parameter=parameter,
        ablation=ablation, selected_ids=chosen.sample_id.tolist(), models={}, valid=reason == 'valid',
        reason=reason, model_id=row.model_id, fit_id=row.fit_id, request_time=observed)
    for head in heads:
        key = (row.model_id, head)
        payload = subset(tables['model_models'], indices['model_models'], key)
        if len(payload) != 1:
            raise ValueError('Phase/head model snapshot missing/duplicated')
        model = json.loads(payload.iloc[0].model_json)
        bundle['models'][head] = model
        stored = subset(tables['model_selected'], indices['model_selected'], key).sort_values('selected_order')
        bins = selected_values(stored, chosen, bundle, head, targets, weights, buckets)
        if reason == 'valid':
            if model is None or model['kind'] != ('ridge' if name.endswith('-3') else 'weighted_tree'):
                raise ValueError('Valid phase/head lacks the required scientific model')
            if name.endswith('-3'):
                verify_ridge(model, bins, targets[head], subset(tables['ridge_moments'], indices['ridge_moments'], key))
            else:
                verify_tree(model, bins, targets[head], weights, subset(tables['model_trace'], indices['model_trace'], key))
        elif model is not None:
            raise ValueError('No-fit phase contains a stale model fallback')
    if snapshot_id(bundle) != row.model_id:
        raise ValueError('Scientific fit snapshot ID differs from source/selected coefficients')
    return bundle


def first_observation(times, cutoff):
    index = times.searchsorted(cutoff)
    return times[index] if index < len(times) and times[index].year == cutoff.year else pd.NaT


def verify_schedule(tables, name, years, parameter, ablation=False):
    parameter = parameter_for(name, parameter)
    fits = tables['model_fits']
    if fits.model_id.duplicated().any() or fits.name.ne(name).any():
        raise ValueError('Fit phase inventory has duplicate/wrong names')
    lookup = {}
    for row in fits.itertuples(index=False):
        cutoff = pd.Timestamp(row.fit_cutoff)
        group = None if pd.isna(row.group) else integer(row.group)
        key = (cutoff, group)
        if (key in lookup or integer(row.year) != cutoff.year or integer(row.parameter) != parameter
                or not isinstance(row.valid, (bool, np.bool_)) or not isinstance(row.ablation, (bool, np.bool_))
                or bool(row.ablation) != ablation):
            raise ValueError('Fit phase key/parameter metadata inconsistent')
        lookup[key] = row
    tables_to_index = ('model_models', 'model_selected', 'model_trace', 'ridge_moments')
    indices = {key: grouped(tables[key]) for key in tables_to_index}
    raw = pd.to_datetime(tables['positions'].vremya).to_numpy()
    times = pd.DatetimeIndex(np.unique(np.r_[raw, raw+np.timedelta64(10, 'm')]))
    groups = range(3) if name.endswith('-3') and not ablation else (None,)
    seen, bundles = set(), []
    for year in years:
        for group in groups:
            cutoff = pd.Timestamp(year=int(year), month=1, day=1)
            for month in (1, 7):
                if month == 7:
                    if bundle['reason'] != 'cold_train':
                        break
                    cutoff = pd.Timestamp(year=int(year), month=7, day=1)
                    if pd.isna(first_observation(times, cutoff)):
                        break
                key = (cutoff, group)
                if key not in lookup:
                    raise ValueError('Mandatory Jan/eligible-Jul request missing')
                seen.add(key)
                chosen = pool(tables['paper_campaigns'], name, cutoff, group, ablation)
                bundle = phase(lookup[key], chosen, name, parameter, ablation, tables, indices,
                               first_observation(times, cutoff))
                bundles.append(bundle)
    if seen != set(lookup):
        raise ValueError('Unregistered/Janvalid-refit/invalid-rescue phase present')
    expected = {(b['model_id'], h) for b in bundles for h in b['models']}
    if set(indices['model_models']) != expected or not set(indices['model_selected']).issubset(expected):
        raise ValueError('Orphan model/selected head journal rows')
    wanted_tree = {(b['model_id'], h) for b in bundles for h, m in b['models'].items()
                   if m is not None and m['kind'] == 'weighted_tree'}
    wanted_ridge = {(b['model_id'], h) for b in bundles for h, m in b['models'].items()
                    if m is not None and m['kind'] == 'ridge'}
    if set(indices['model_trace']) != wanted_tree or set(indices['ridge_moments']) != wanted_ridge:
        raise ValueError('Orphan/missing weighted/ridge arithmetic journals')
    return bundles
