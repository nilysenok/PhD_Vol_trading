"""Closed-label selection and generic Jan/eligible-Jul fit snapshots."""
import numbers
import numpy as np
import pandas as pd
from c109_ids import scientific, snapshot_id
from c109_spec import GROUPS, MIN_TRAIN, parameter_for
from c109_models import fit_integer, bin_features, target_ticks, exact_vector
from c109_ridge import fit_ridge


def selected_samples(samples, name, cutoff, group, ablation):
    chosen = samples[(samples.centre_id == name)&samples.defined.astype(bool)
        &(samples.status == 'closed')&(pd.to_datetime(samples.label_end) < cutoff)
        &(pd.to_datetime(samples.signal_time) >= pd.Timestamp('2014-01-01'))].copy()
    if name.endswith('-3') and not ablation:
        if isinstance(group, bool) or group not in range(3):
            raise ValueError('Primary ridge fit needs its fixed held-out group')
        chosen = chosen[~chosen.ticker.isin(GROUPS[group])]
    elif group is not None:
        raise ValueError('Group applies only to primary ridge complement fits')
    chosen = chosen.sort_values(['signal_time', 'ticker', 'centre_id'], kind='stable')
    if chosen.sample_id.duplicated().any():
        raise ValueError('Duplicate selected paper identity')
    if (pd.to_datetime(chosen.label_end) <= pd.to_datetime(chosen.signal_time)).any():
        raise ValueError('Closed paper label cannot precede its own signal')
    return chosen


def validation(chosen, name):
    features = chosen[[f'x{i}' for i in range(8)]].to_numpy(dtype=float, na_value=np.nan)
    y = chosen.y_exc.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(features).all() and np.isfinite(y).all()
    if name.endswith('-2'):
        u = chosen.U.tolist()
        finite = finite and all(isinstance(x, numbers.Integral) and
            not isinstance(x, (bool, np.bool_)) for x in u)
    if not finite:
        return False, {}, None
    targets = {'return': target_ticks(y)}
    if name.endswith('-2'):
        targets['utility'] = [1000000*int(x) for x in u]
    return True, targets, bin_features(features)


def empty_bundle(name, cutoff, group, parameter, ablation):
    heads = ('return', 'utility') if name.endswith('-2') else ('return',)
    return dict(name=name, year=cutoff.year, fit_cutoff=cutoff, group=group, parameter=parameter,
        ablation=bool(ablation), valid=False, reason='not_requested', n=0, selected_ids=[],
        label_ends=[], weights=[], age_buckets=[], target_ticks={},
        models={head: None for head in heads},
        fit_id=f'{name}:{cutoff.isoformat()}:{group}', request_time=pd.NaT)


def fit_cutoff(samples, name, cutoff, *, group=None, parameter=None, ablation=False):
    cutoff = pd.Timestamp(cutoff)
    if cutoff != cutoff.normalize() or (cutoff.month, cutoff.day) not in ((1, 1), (7, 1)):
        raise ValueError('Only exact Jan1/Jul1 midnight C109 cutoffs are defined')
    parameter = parameter_for(name, parameter)
    chosen = selected_samples(samples, name, cutoff, group, ablation)
    result = empty_bundle(name, cutoff, group, parameter, ablation)
    result.update(n=len(chosen), selected_ids=chosen.sample_id.tolist(),
        label_ends=pd.to_datetime(chosen.label_end).tolist(), weights=[None]*len(chosen),
        age_buckets=[None]*len(chosen))
    valid, targets, bins = validation(chosen, name)
    result['target_ticks'] = targets
    if not valid:
        result['reason'] = 'invalid_selected'
    elif len(chosen) < MIN_TRAIN:
        result['reason'] = 'cold_train'
    else:
        weights = [1]*len(chosen)
        if name.endswith('-1') and not ablation:
            ages = ((cutoff-pd.to_datetime(chosen.signal_time).dt.normalize())/pd.Timedelta(days=1)).astype(int)
            buckets = [int(x)//parameter for x in ages]
            maximum = max(buckets)
            weights = [2**(maximum-x) for x in buckets]
            result['age_buckets'] = buckets
        result['weights'] = weights
        if name.endswith('-3'):
            result['models']['return'] = fit_ridge(bins, targets['return'])
        else:
            result['models'] = {head: fit_integer(bins, values, weights=weights)
                                for head, values in targets.items()}
        result.update(valid=True, reason='valid')
    result['model_id'] = snapshot_id(result)
    return result


def first_observation(times, cutoff):
    index = times.searchsorted(cutoff)
    if index == len(times) or times[index].year != cutoff.year:
        return pd.NaT
    return times[index]


def train_schedule(samples, name, years, *, observed_times, parameter=None, ablation=False):
    parameter = parameter_for(name, parameter)
    times = pd.DatetimeIndex(observed_times).sort_values().unique()
    if times.hasnans:
        raise ValueError('Observed callback timestamps must be defined')
    groups = range(3) if name.endswith('-3') and not ablation else (None,)
    result = []
    for year in sorted(set(exact_vector(years))):
        if year < 2015:
            raise ValueError('Real policy years start2015')
        january = pd.Timestamp(year=year, month=1, day=1)
        for group in groups:
            when = first_observation(times, january)
            bundle = (empty_bundle(name, january, group, parameter, ablation) if pd.isna(when)
                else fit_cutoff(samples, name, january, group=group, parameter=parameter, ablation=ablation))
            bundle.update(request_time=when)
            bundle['model_id'] = snapshot_id(bundle)
            result.append(bundle)
            if bundle['reason'] != 'cold_train':
                continue
            july = pd.Timestamp(year=year, month=7, day=1)
            when = first_observation(times, july)
            if pd.notna(when):
                rescued = fit_cutoff(samples, name, july, group=group, parameter=parameter, ablation=ablation)
                rescued.update(request_time=when)
                result.append(rescued)
    return sorted(result, key=lambda x: (x['fit_cutoff'], -1 if x['group'] is None else x['group']))


def asof_bundle(schedule, ticker, time, *, group_for):
    time = pd.Timestamp(time)
    group = group_for(ticker) if schedule and schedule[0]['name'].endswith('-3') and not schedule[0]['ablation'] else None
    candidates = [b for b in schedule if b['year'] == time.year and b['group'] == group
        and b['fit_cutoff'] <= time and pd.notna(b['request_time']) and b['request_time'] <= time]
    return max(candidates, key=lambda x: x['fit_cutoff']) if candidates else None
