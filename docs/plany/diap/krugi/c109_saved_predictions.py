"""Complete saved current-head traversal inventory, no predictor training."""
import numpy as np
import pandas as pd
from c107_saved_models import decimal
from c109_models import integer, round_even_ratio
from c109_ridge import decode
from c109_spec import group_for


def prediction(model, bins):
    if model['kind'] == 'ridge':
        coefficients = [decode(x) for x in model['coefficients']]
        value = coefficients[0]+sum(coefficients[j+1]*(2*bins[j]-7) for j in range(8))
        return round_even_ratio(value.numerator, value.denominator)
    value = integer(model['f0'])
    for tree in model['trees']:
        node = tree
        while 'leaf' not in node:
            feature, boundary = integer(node['feature']), integer(node['boundary'])
            node = node['left'] if bins[feature] <= boundary else node['right']
        value += integer(node['leaf'])
    return value


def phase_index(bundles):
    result = {}
    for bundle in bundles:
        result.setdefault((bundle['year'], bundle['group']), []).append(bundle)
    for key in result:
        result[key].sort(key=lambda b: b['fit_cutoff'])
    return result


def current(index, name, ticker, clock, ablation):
    group = group_for(ticker) if name.endswith('-3') and not ablation else None
    candidates = [b for b in index.get((clock.year, group), []) if b['fit_cutoff'] <= clock
        and pd.notna(b['request_time']) and b['request_time'] <= clock]
    return candidates[-1] if candidates else None


def gate(name, scores, parameter, ablation):
    if name.endswith('-2'):
        return scores['return'] > 150000 and (ablation or scores['utility'] > parameter)
    return scores['return'] > (parameter if name.endswith('-3') else 150000)


def verify_predictions(tables, bundles, name, parameter, ablation):
    saved, lookup, seen = {}, {}, set()
    for row in tables['model_predictions'].itertuples(index=False):
        key = (pd.Timestamp(row.clock), row.ticker, row.model_id, row.head)
        if key in saved or row.role != 'current_entry':
            raise ValueError('Duplicate/unknown prediction role/head inventory')
        saved[key] = row
    index = phase_index(bundles)
    for own in tables['opportunities'].itertuples(index=False):
        clock = pd.Timestamp(own.signal_time)
        key = (clock, own.ticker)
        if key in lookup or own.parameter != parameter:
            raise ValueError('Duplicate opportunity or changing centre parameter')
        bundle = current(index, name, own.ticker, clock, ablation) if own.ready else None
        scores = {}
        if bundle is not None and bundle['valid']:
            bins = [integer(getattr(own, f'b{i}')) for i in range(8)]
            if not all(0 <= b < 8 for b in bins):
                raise ValueError('Defined scoring bins out of range')
            for head, model in bundle['models'].items():
                score = prediction(model, bins)
                scores[head] = score
                identity = (clock, own.ticker, bundle['model_id'], head)
                if identity not in saved:
                    raise ValueError('Missing valid-ready prediction head/cohort')
                row = saved[identity]
                if (integer(row.year) != clock.year or pd.Timestamp(row.fit_cutoff) != bundle['fit_cutoff']
                        or row.fit_id != bundle['fit_id'] or decimal(row.score_ticks) != score
                        or [integer(getattr(row, f'b{i}')) for i in range(8)] != bins):
                    raise ValueError('Prediction used wrong cutoff/bin/snapshot/traversal')
                seen.add(identity)
        lookup[key] = dict(row=own, bundle=bundle, scores=scores,
            passed=bool(scores and gate(name, scores, parameter, ablation)))
    if seen != set(saved):
        raise ValueError('Unexpected stale/no-fit/duplicate prediction evidence')
    return lookup
