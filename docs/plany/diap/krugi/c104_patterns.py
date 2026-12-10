"""Pure C104 features/pattern primitives. No historical loader or model fit."""
import numpy as np
import pandas as pd
from c103_inputs import normalize, standard_days

EXTREMA_COLUMNS = ['kind', 'center_bar', 'confirmation_bar', 'value',
                   'center_time', 'confirmation_time']


def prepare(raw):
    b = normalize(raw)
    d = standard_days(b)
    d['R1'], d['R2'] = 2*d.P-d.low, d.P+d.high-d.low
    dates = pd.DatetimeIndex(b.den.unique())
    previous = d.index.searchsorted(dates, side='left')-1
    fields = ('P', 'S1', 'R1', 'R2', 'atr20', 'vol20', 'close')
    days = pd.DataFrame(index=dates)
    for field in fields:
        days[field] = [d[field].iloc[j] if j >= 0 else np.nan for j in previous]
    weighted = (b.typical*b.vplus).groupby(b.den).cumsum()
    volume = b.vplus.groupby(b.den).cumsum()
    w = weighted/volume.where(volume > 0)
    standard = ((b.minute >= 600) & (b.minute < 1140) &
                (b.vremya.dt.weekday < 5)).to_numpy()
    return dict(bars=b, standard=d, days=days, vwap=w.to_numpy(),
                standard_mask=standard)


def confirmed_extrema(raw, m=1, standard=False):
    """Every raw confirmed extremum; center index is never availability time."""
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError('Positive integer radius required')
    b = normalize(raw)
    times, close, volume = b.vremya.to_numpy(), b.close.to_numpy(), b.vplus.to_numpy()
    dates = b.den.to_numpy()
    allowed = np.ones(len(b), dtype=bool)
    if standard:
        allowed = ((b.minute >= 600) & (b.minute < 1140) &
                   (b.vremya.dt.weekday < 5)).to_numpy()
    out = []
    for end in range(2*m, len(b)):
        first, center = end-2*m, end-m
        sl = slice(first, end+1)
        if dates[first] != dates[end] or not allowed[sl].all() or not (volume[sl] > 0).all():
            continue
        if not (np.diff(times[sl]) == np.timedelta64(10, 'm')).all():
            continue
        values = np.r_[close[first:center], close[center+1:end+1]]
        kind = 'low' if close[center] < values.min() else 'high' if close[center] > values.max() else None
        if kind is not None:
            out.append(dict(kind=kind, center_bar=center, confirmation_bar=end,
                value=float(close[center]), center_time=b.vremya.iloc[center],
                confirmation_time=b.decision_time.iloc[end]))
    return pd.DataFrame(out, columns=EXTREMA_COLUMNS)


def compressed_update(sequence, item):
    """Mutates only working pattern list, never the confirmed stream/journal."""
    if not sequence or sequence[-1]['kind'] != item['kind']:
        sequence.append(dict(item))
        return 'append'
    old = sequence[-1]['value']
    better = item['value'] < old if item['kind'] == 'low' else item['value'] > old
    if better:
        sequence[-1] = dict(item)
        return 'replace'
    return 'ignore'


def pnf_update(state, n, reversal):
    """One original bar can cause at most one direction reversal."""
    state = dict(state)
    down = False
    if 'initial' not in state:
        state.update(initial=int(n), direction='neutral', last_X=None)
    elif state['direction'] == 'neutral':
        if n >= state['initial']+1:
            state.update(direction='X', maxbox=int(n))
        elif n <= state['initial']-1:
            state.update(direction='O', minbox=int(n))
    elif state['direction'] == 'X':
        if n > state['maxbox']:
            state['maxbox'] = int(n)
        elif n <= state['maxbox']-reversal:
            state.update(last_X=state['maxbox'], direction='O', minbox=int(n))
            down = True
    else:
        if n < state['minbox']:
            state['minbox'] = int(n)
        elif n >= state['minbox']+reversal:
            state.update(direction='X', maxbox=int(n))
    return state, down


def six_weekday_cap(entry):
    day, count = pd.Timestamp(entry).normalize(), 0
    while count < 6:
        day += pd.Timedelta(days=1)
        count += int(day.weekday() < 5)
    return day+pd.Timedelta(hours=10)
