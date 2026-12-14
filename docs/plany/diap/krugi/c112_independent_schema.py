"""Explicit nullable integer/boolean and string schemas, including empty frames."""
import numbers
import numpy as np
import pandas as pd
from c112_independent_spec import EVENT_COLUMNS, MODEL_COLUMNS

SCHEMAS = {
 'events': EVENT_COLUMNS,
 'source_freeze': EVENT_COLUMNS+['policy_id', 'domain_checked', 'window_ready',
    'actual_free', 'source_status', 'source_open', 'source_high', 'source_low',
    'source_close', 'source_volume', 'frozen_level', 'mode', 'variant', 'source_bar', 'source_time', 'source_date'],
 'positions': ['ticker', 'bar', 'timestamp', 'position', 'campaign', 'pending_after_close'],
 'waiting': ['ticker', 'bar', 'bar_start', 'decision_time', 'current_date',
    'source_date', 'source_id', 'policy_id', 'state_before', 'state_after',
    'followup_bar', 'positive', 'expiry', 'expired', 'expiry_reason', 'count',
    'retested', 'pending', 'position'],
 'decisions': ['decision_id', 'source_id', 'source_bar', 'source_time',
    'acceptance_bar', 'acceptance_time', 'bar', 'decision_time', 'phase',
    'policy_id', 'mode', 'variant', 'action', 'reason', 'B', 'D', 'observed_low',
    'observed_close', 'L_star', 'predicate'],
 'instructions': ['source_id', 'policy_id', 'source_bar', 'source_time',
    'acceptance_bar', 'acceptance_time', 'bar', 'decision_time', 'target',
    'reason', 'mode', 'variant'],
 'ledger': ['ticker', 'bar', 'timestamp', 'old_x', 'x', 'delta_x', 'fee', 'price',
    'source_id', 'policy_id', 'reason', 'campaign', 'cap', 'mode', 'variant',
    'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time'],
 'campaigns': ['ticker', 'source_id', 'policy_id', 'source_bar', 'source_time',
    'acceptance_bar', 'acceptance_time', 'entry_bar', 'entry', 'exit_bar',
    'exit', 'status', 'cap', 'mode', 'variant', 'campaign'],
 'modes': ['ticker', 'source_id', 'policy_id', 'source_bar', 'source_time',
    'acceptance_bar', 'acceptance_time', 'entry_bar', 'entry', 'cap',
    'mode', 'variant'],
 'model_states': MODEL_COLUMNS,
}
SCHEMAS = {key: columns if 'ticker' in columns else ['ticker']+columns for key,columns in SCHEMAS.items() if key != 'model_states'} | {'model_states': MODEL_COLUMNS}
SCHEMAS['executions'] = SCHEMAS['ledger']
INTEGERS = {'bar', 'source_bar', 'acceptance_bar', 'entry_bar', 'exit_bar',
            'followup_bar', 'count', 'campaign', 'pending_after_close', 'year', 'requests', 'trained', 'teacher_requests',
            *[f'b{i}' for i in range(4)]}
BOOLEANS = {'source_ready', 'quota_burned', 'common_ready', 'admission_ready',
    'domain_checked', 'window_ready', 'actual_free',
    'positive', 'expired', 'retested', 'pending', 'predicate'}
TIMES = {'signal_start', 'signal_time', 'signal_date', 'timestamp', 'bar_start',
    'decision_time', 'current_date', 'source_date', 'source_time', 'acceptance_time',
    'expiry', 'cap', 'entry', 'exit', 'entry_time', 'exit_time', 'cutoff'}
STRINGS = {'source_id', 'ticker', 'strategy', 'reason', 'policy_id', 'source_status',
    'mode', 'variant', 'state_before', 'state_after', 'expiry_reason',
    'decision_id', 'phase', 'action', 'status', 'model_id'}


def frame(name, records=()):
    data = {}
    for key in SCHEMAS[name]:
        values = [row.get(key) for row in records]
        defined = [x for x in values if x is not None and x is not pd.NA]
        if key in INTEGERS:
            if any(not isinstance(x, numbers.Integral) or isinstance(x, (bool, np.bool_))
                   or not -2**63 <= int(x) < 2**63 for x in defined):
                raise ValueError('C112 integral index required: '+key)
            data[key] = pd.array(values, dtype='Int64')
        elif key in BOOLEANS:
            if any(not isinstance(x, (bool, np.bool_)) for x in defined):
                raise ValueError('C112 boolean flag required: '+key)
            data[key] = pd.array(values, dtype='boolean')
        elif key in TIMES:
            data[key] = pd.to_datetime(values)
        elif key in STRINGS:
            if any(not isinstance(x, str) for x in defined):
                raise ValueError('C112 string ID required: '+key)
            data[key] = pd.array(values, dtype='string')
        else:
            data[key] = pd.Series(values, dtype='float64')
    return pd.DataFrame(data, columns=SCHEMAS[name])
