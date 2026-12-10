"""Pure event records and shared C104 availability, without execution prices."""
import numpy as np
import pandas as pd
from c104_spec import AUX_KEYS, EVENT_COLUMNS, MODES
from c104_patterns import prepare


def context_for(raw, context):
    return prepare(raw) if context is None else context


def ready(day):
    return bool(np.isfinite(day.atr20) and day.atr20 > 0 and
                np.isfinite(day.vol20) and day.vol20 > 0)


def event(b, i, name, parameter, target=np.inf, lower=-np.inf,
          eligible=True, reason='', **metadata):
    row = b.iloc[i]
    out = dict(signal_bar=int(i), signal_time=row.decision_time,
        eligible=bool(eligible), reason=reason, name=name, parameter=parameter,
        mode=MODES[name], target=float(target), lower=float(lower),
        cap=pd.NaT if name == 'S5-3' else row.den+pd.Timedelta(hours=18))
    out.update(metadata)
    return out


def finish(events, diagnostics, **aux):
    result = {key: pd.DataFrame() for key in AUX_KEYS}
    result['events'] = pd.DataFrame(events) if events else pd.DataFrame(columns=EVENT_COLUMNS)
    result['diagnostics'] = pd.DataFrame(diagnostics)
    for key, value in aux.items():
        result[key] = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
    return result


def daily_diagnostics(ctx):
    b = ctx['bars']
    return [dict(day=day, raw_bars=len(indices), ready=ready(ctx['days'].loc[day]),
                 weekday=day.weekday() < 5)
            for day, indices in b.groupby('den').indices.items()]


def confirmation_map(table):
    lookup = {}
    for item in table.to_dict('records'):
        lookup.setdefault(int(item['confirmation_bar']), []).append(item)
    return lookup


def pattern_record(i, sequence, action):
    return dict(bar=int(i), action=action,
        centers=[int(x['center_bar']) for x in sequence],
        kinds=[x['kind'] for x in sequence], values=[x['value'] for x in sequence])
