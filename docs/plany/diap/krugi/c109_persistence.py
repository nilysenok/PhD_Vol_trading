"""Typed immutable C109 model/selection journals, including cold requests."""
import json
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c107_persistence import persisted as base_persisted, integer_column, calendar_table
from c109_models import bin_features

SELECTED = ['model_id', 'fit_id', 'name', 'year', 'fit_cutoff', 'group', 'head', 'selected_order',
    'sample_id', 'signal_time', 'ticker', 'centre_id', 'label_end', 'y_exc', 'U',
    'target_ticks', 'weight', 'age_bucket', *[f'x{i}' for i in range(8)], *[f'b{i}' for i in range(8)]]


def parameter_column(series):
    values = []
    for value in series:
        if value is None or value is pd.NA:
            values.append(pd.NA)
            continue
        if isinstance(value, (bool, np.bool_)):
            raise ValueError('Boolean C109 parameter publication')
        if isinstance(value, (int, np.integer)):
            number = int(value)
        elif isinstance(value, (float, np.float64)):
            if not np.isfinite(value) or abs(value) > 2**53-1 or int(value) != value:
                raise ValueError('Nonintegral/nonfinite/unsafe C109 parameter publication')
            number = int(value)
        else:
            raise TypeError('Expected bounded numeric C109 parameter publication')
        if not -2**63 <= number < 2**63:
            raise ValueError('Out-of-int64 C109 parameter publication')
        values.append(number)
    return pd.Series(values, index=series.index, name=series.name, dtype='Int64')


def persisted(frame):
    if 'parameter' in frame:
        frame = frame.copy()
        frame['parameter'] = parameter_column(frame['parameter'])
    out = base_persisted(frame)
    for column in ('group', 'U', 'age_bucket', 'stage', 'feature', 'boundary'):
        if column in out:
            out[column] = integer_column(out[column])
    return out


def selected_table(samples, bundle, head):
    if not bundle['selected_ids']:
        return []
    rows = samples.set_index('sample_id', drop=False).loc[bundle['selected_ids']]
    x = rows[[f'x{i}' for i in range(8)]].to_numpy(dtype=float, na_value=np.nan)
    finite, bins = np.isfinite(x).all(axis=1), np.full(x.shape, -1, np.int16)
    bins[finite] = bin_features(x[finite])
    ticks = bundle['target_ticks'].get(head, [None]*len(rows))
    result = []
    for order, row in enumerate(rows.to_dict('records')):
        item = {key: row.get(key) for key in ('sample_id', 'signal_time', 'ticker', 'centre_id',
            'label_end', 'y_exc', 'U', *[f'x{i}' for i in range(8)])}
        item.update({key: bundle[key] for key in ('model_id', 'fit_id', 'name', 'year', 'fit_cutoff', 'group')})
        item.update(head=head, selected_order=order,
            target_ticks=None if ticks[order] is None else str(ticks[order]),
            weight=None if bundle['weights'][order] is None else str(bundle['weights'][order]),
            age_bucket=bundle['age_buckets'][order], **{f'b{i}': int(bins[order, i]) for i in range(8)})
        result.append(item)
    return result


def empty_selected():
    result = pd.DataFrame({key: pd.Series(dtype=object) for key in SELECTED})
    for key in ('fit_cutoff', 'signal_time', 'label_end'):
        result[key] = pd.Series(dtype='datetime64[ns]')
    for key in ('year', 'selected_order', *[f'b{i}' for i in range(8)]):
        result[key] = pd.Series(dtype='int64')
    for key in ('y_exc', *[f'x{i}' for i in range(8)]):
        result[key] = pd.Series(dtype=float)
    for key in ('U', 'group', 'age_bucket'):
        result[key] = pd.Series(dtype='Int64')
    return result


def trace_rows(model, bundle, head):
    result = []
    for node in model.get('trace', []):
        item = dict(model_id=bundle['model_id'], head=head)
        for key in ('stage', 'path', 'count', 'weight_sum', 'residual_sum', 'membership_sha256',
                    'feature', 'boundary', 'gain_numerator', 'gain_denominator', 'leaf'):
            value = node.get(key)
            item[key] = (str(value) if value is not None and key in
                ('count', 'weight_sum', 'residual_sum', 'gain_numerator', 'gain_denominator', 'leaf') else value)
        result.append(item)
    return result


def model_tables(samples, schedule):
    fits, models, selected, traces, moments = [], [], [], [], []
    for bundle in schedule:
        fields = ('name', 'year', 'fit_cutoff', 'request_time', 'group', 'valid', 'reason', 'n',
                  'model_id', 'fit_id', 'parameter', 'ablation')
        fits.append({key: bundle[key] for key in fields})
        for head, model in bundle['models'].items():
            models.append(dict(model_id=bundle['model_id'], head=head, model_json=canonical(model)))
            selected.extend(selected_table(samples, bundle, head))
            if model is not None and model['kind'] == 'weighted_tree':
                traces.extend(trace_rows(model, bundle, head))
            elif model is not None:
                moments.append(dict(model_id=bundle['model_id'], head=head,
                    matrix_json=canonical(model['matrix']), rhs_json=canonical(model['rhs']),
                    coefficients_json=canonical(model['coefficients'])))
    selection = pd.DataFrame(selected, columns=SELECTED) if selected else empty_selected()
    return dict(model_fits=persisted(pd.DataFrame(fits)),
        model_models=persisted(pd.DataFrame(models, columns=['model_id', 'head', 'model_json'])),
        model_selected=persisted(selection),
        model_trace=persisted(pd.DataFrame(traces, columns=['model_id', 'head', 'stage', 'path', 'count',
            'weight_sum', 'residual_sum', 'membership_sha256', 'feature', 'boundary',
            'gain_numerator', 'gain_denominator', 'leaf'])),
        ridge_moments=persisted(pd.DataFrame(moments, columns=['model_id', 'head',
            'matrix_json', 'rhs_json', 'coefficients_json'])))
