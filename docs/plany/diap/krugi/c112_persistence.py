"""Typed C112 schemas before inference and after sparse concat, without models."""
import numbers
import numpy as np
import pandas as pd
from c104_artifacts import canonical

INDEX = {'bar', 'source_bar', 'acceptance_bar', 'entry_bar', 'exit_bar', 'campaign',
    'pending_after_close', 'count', 'followup_bar', 'year', 'n', 'requests', 'trained',
    'teacher_requests', 'retest_count', 'b0', 'b1', 'b2', 'b3'}
BOOL = {'source_ready', 'quota_burned', 'common_ready', 'admission_ready',
    'domain_checked', 'window_ready', 'actual_free', 'expired', 'positive',
    'retested', 'pending', 'predicate', 'selected'}
TIME = {'timestamp', 'bar_start', 'signal_start', 'signal_time', 'signal_date',
    'decision_time', 'current_date', 'source_date', 'source_time', 'acceptance_time',
    'entry', 'exit', 'cap', 'cutoff'}
TEXT = {'source_id', 'ticker', 'strategy', 'policy_id', 'mode', 'variant', 'status',
    'source_status', 'state_before', 'state_after', 'expiry_reason', 'reason', 'phase',
    'action', 'decision_id', 'model_id', 'selected_ids'}


def frame(records, columns):
    result = {}
    for key in columns:
        values = [row.get(key) for row in records]
        actual = [v for v in values if v is not None and v is not pd.NA]
        if key in INDEX:
            if any(not isinstance(v, numbers.Integral) or isinstance(v, (bool, np.bool_))
                   or not -2**63 <= int(v) < 2**63 for v in actual):
                raise ValueError('C112 index changed/coerced: '+key)
            result[key] = pd.array(values, dtype='Int64')
        elif key in BOOL:
            if any(not isinstance(v, (bool, np.bool_)) for v in actual):
                raise ValueError('C112 flag changed/coerced: '+key)
            result[key] = pd.array(values, dtype='boolean')
        elif key in TIME:
            result[key] = pd.to_datetime(values)
        elif key in TEXT:
            if any(not isinstance(v, str) for v in actual):
                raise ValueError('C112 ID/text changed/coerced: '+key)
            result[key] = pd.array(values, dtype='string')
        else:
            result[key] = [canonical(v) if isinstance(v, (dict, list, tuple)) else v for v in values]
    return pd.DataFrame(result, columns=columns)


def concat(parts, columns=None):
    columns = list(columns) if columns is not None else list(dict.fromkeys(k for p in parts for k in p.columns))
    return frame([row for part in parts for row in part.to_dict('records')], columns)


def empty_models():
    return frame([], ['policy_id', 'year', 'cutoff', 'status', 'model_id',
                      'requests', 'trained', 'teacher_requests'])
