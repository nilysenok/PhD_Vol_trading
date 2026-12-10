"""Single-bar C105 non-peer states; pure, no history loader."""
import numpy as np
import pandas as pd
from c105_models import hmm_step, fit_bellman, price_bin


def hourly_values(context, ablation=False):
    h, result, previous = context['hours'], {}, None
    for end in range(2, len(h)):
        part = h.iloc[end-2:end+1]
        starts = pd.DatetimeIndex(part.start)
        consecutive = (np.diff(starts.asi8) == pd.Timedelta(hours=1).value).all()
        valid = consecutive and starts.normalize().nunique() == 1 and (part.q > 0).all()
        if not valid:
            previous = None
            continue
        q = part.q.to_numpy()
        s = part.W.to_numpy()*q
        f = (s.sum()-s)/(q.sum()-q)
        w = s.sum()/q.sum()
        row = h.iloc[end]
        j = np.nan
        if previous is not None and row.start-previous['start'] == pd.Timedelta(hours=1):
            a = context['levels'].A.iloc[int(row.bar)]
            j = (w-previous['W'])/a if ablation else np.min(f-previous['F'])/a
        result[int(row.bar)] = dict(J=float(j), W=float(w), F=f.tolist(),
                                    B=float(w if ablation else min(f)))
        previous = dict(start=row.start, W=w, F=f)
    return result


def daily_state():
    return dict(hmm={}, armed=False, Tarm=None, used=False, group=None, base=None,
                previous_D=np.nan, previous_di=np.nan, initialized=None)


def ordinary(context, i, name, parameter, state, hour, episodes, ablation):
    row, level = context['bars'].iloc[i], context['levels'].iloc[i]
    prefix = context['prefix'].iloc[i]
    values = dict(W=float(prefix.W), T=float(prefix['T']), npos=int(prefix.npos))
    event, guard, payload = False, False, {}
    positive = row.vplus > 0
    if name == 'S5-2':
        state['hmm'] = hmm_step(state['hmm'], row.close, positive, ablation)
        values.update(state['hmm'])
        event = positive and state['hmm']['n'] >= 8 and state['hmm']['pi'] >= parameter
        guard = level.P <= row.close < level.R1
        payload = dict(target=float(level.R1), lower=float(level.S1))
    elif name == 'S5-3':
        b = context['bars']
        previous = int(context['previous_standard'][i])
        event = (positive and 600 <= row.minute < 1140 and previous >= 0
                 and b.close.iloc[previous] <= level.R1 < row.close)
        fit = state['fit']
        cell = price_bin(row.close, level.R1, level.A) if level.ready else 0
        guard = fit['valid'] and fit['n'][0, cell] >= 5 and fit['Q'][0, cell] > .0015
        payload = dict(fit=fit, lower=float(level.S1), R1=float(level.R1), A=float(level.A))
        values.update(fit_valid=fit['valid'], fit_reason=fit['reason'], cell=cell)
    elif name == 'S6-1':
        values.update(hour.get(i, dict(J=np.nan, W=np.nan, F=[], B=np.nan)))
        event = positive and values['J'] >= parameter
        guard = row.close > values['W']
        payload = dict(lower=values['B']-.25*level.A)
    elif name == 'S6-2':
        t = state['Tarm'] if ablation and state['armed'] else prefix['T']
        d = (prefix.W-t)/level.A
        previous = context['prefix'].npos.iloc[i-1] if i > 0 else 0
        ready = i > 0 and context['bars'].den.iloc[i-1] == row.den and min(prefix.npos, previous) >= 6
        values.update(D=float(d), T=float(t))
        if positive and ready and level.ready:
            if not state['armed'] and d <= 0:
                state.update(armed=True, Tarm=float(prefix['T']))
            elif state['armed']:
                event = d >= parameter
        guard = row.close < t
        payload = dict(lower=float(row.close-level.A), Tarm=state['Tarm'])
    return event, guard, payload, values


def fit_journal(fit, day):
    records = []
    for k in range(12):
        for b in range(4):
            records.append(dict(day=day, fit_time=fit['fit_time'], k=k, b=b,
                Q=fit['Q'][k, b], V=fit['V'][k, b], n=int(fit['n'][k, b]),
                valid=fit['valid'], reason=fit['reason']))
    selected = [dict(day=day, fit_time=fit['fit_time'], selected_rank=j,
                    episode_id='|'.join(ident), label_end=end)
                for j, (ident, end) in enumerate(zip(fit['selected_ids'], fit['label_ends']))]
    return records, selected
