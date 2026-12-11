"""Lossless exact integers BEFORE DataFrame inference, no repair or models."""
import json
import numbers
import numpy as np
import pandas as pd
from c104_artifacts import canonical

EXACT_COLUMNS = {'FY', 'FU', 'numerator', 'denominator', 'target_ticks', 'ticks', 'utility',
    'utility_ticks', 'residual_sum', 'gain_numerator', 'gain_denominator',
    'leaf', 'f0', 'sum', 'prior_numerator', 'prior_denominator'}
INDEX_COLUMNS = {'bar', 'entry_bar', 'exit_bar', 'window_start', 'window_end', 'year',
    'n', 'campaign', 'acceptance_bar', 'selected_order', 'target', 'b0', 'b1', 'b2', 'b3'}


def encoded_scalar(key, value):
    if key in EXACT_COLUMNS and value is not None and value is not pd.NA:
        if isinstance(value, str):
            exact_string(value)
            return value
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
            raise ValueError('Exact field must be an integer before DataFrame inference: '+key)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, numbers.Integral):
        return str(int(value)) if key in EXACT_COLUMNS or abs(int(value)) >= 2**53 else int(value)
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return canonical(value)
    return value


def frame(records, columns=None):
    safe = [{key: encoded_scalar(key, value) for key, value in row.items()} for row in records]
    keys = list(columns) if columns is not None else list(dict.fromkeys(k for row in safe for k in row))
    output = {}
    for key in keys:
        values = [row.get(key) for row in safe]
        actual = [v for v in values if v is not None and v is not pd.NA]
        if key in INDEX_COLUMNS and all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in actual):
            output[key] = pd.array(values, dtype='Int64')
        else:
            output[key] = values
    return pd.DataFrame(output, columns=keys)


def exact_string(value):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError('Exact integer requires canonical decimal string')
    parsed = int(value)
    if str(parsed) != value:
        raise ValueError('Noncanonical exact integer string')
    return parsed


def model_tables(snapshots):
    rows = []
    for year, snapshot in sorted(snapshots.items()):
        rows.append(dict(year=int(year), cutoff=snapshot['cutoff'], n=snapshot['n'],
            status=snapshot['status'], model_id=snapshot['model_id'],
            selected_ids=canonical(snapshot['selected_ids']),
            model_json=canonical(snapshot['model'])))
    return frame(rows, ['year', 'cutoff', 'n', 'status', 'model_id', 'selected_ids', 'model_json'])


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON evidence key')
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs)
