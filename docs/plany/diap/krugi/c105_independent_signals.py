"""Own C105 closed-bar automata, fixed sign model and whole-price labels."""
import numpy as np
import pandas as pd
from c105_independent_models import sign_step, price_bin, stopping_policy
from c105_independent_paper import episodes
from c105_independent_peers import base, cohort, value


def hours(ctx, ablation=False):
    b, completed = ctx['bars'], {}
    for start, part in b.groupby(b.vremya.dt.floor('h')):
        expected = pd.date_range(start, periods=6, freq='10min')
        if len(part) == 6 and pd.DatetimeIndex(part.vremya).equals(expected) and part.vplus.sum() > 0:
            completed[start] = (float((part.typical*part.vplus).sum()), float(part.vplus.sum()), int(part.index[-1]))
    output = {}
    for start, (_, _, last) in completed.items():
        starts = [start-pd.Timedelta(hours=j) for j in [3,2,1,0]]
        if not all(s in completed and s.normalize() == start.normalize() for s in starts):
            continue
        sums = np.array([completed[s][0] for s in starts]);vol = np.array([completed[s][1] for s in starts])
        left, right = sums[:3], sums[1:];ql, qr = vol[:3], vol[1:]
        f0 = [(left.sum()-left[j])/(ql.sum()-ql[j]) for j in range(3)]
        f1 = [(right.sum()-right[j])/(qr.sum()-qr[j]) for j in range(3)]
        w0, w1 = left.sum()/ql.sum(), right.sum()/qr.sum()
        a = ctx['levels'].A.iloc[last]
        output[last] = dict(J=float((w1-w0)/a if ablation else min(np.array(f1)-f0)/a),
                            W=float(w1), B=float(w1 if ablation else min(f1)), F=f1)
    return output


def peer(ctxs, ticker, i, name, threshold, state, ablation):
    ctx = ctxs[ticker];row = ctx['bars'].iloc[i];level = ctx['levels'].iloc[i]
    debt = name == 'S6-3';positive = row.vplus > 0
    if debt and row.decision_time <= row.den+pd.Timedelta(hours=11):
        return False, False, {}, {}
    if state['base'] is None and positive:
        own = base(ctx, i, debt, ablation)
        group = {} if debt and ablation else cohort(ctxs, ticker, row.decision_time, debt, ablation)
        if own is not None and group is not None:
            state.update(base=own, group=group, init=i)
    if state['base'] is None:
        return False, False, {}, {}
    frozen = state['base'];benchmark = value(ctxs, state['group'], row.decision_time, debt)
    if debt:
        di = (ctx['prefix'].W.iloc[i]-frozen['W0'])/frozen['A']
        gi = (row.close-frozen['W0'])/frozen['A']
        qualifies = di >= threshold if ablation else benchmark-di >= threshold and benchmark > 0
        event = state['init'] != i and positive and di > state['previous'] and qualifies
        guard = gi > di if ablation else di < gi < benchmark
        state['previous'] = di
        payload = dict(lower=float(row.close-frozen['A']))
        vals = dict(B=benchmark, di=di, gi=gi)
    else:
        z = (row.close-frozen['P'])/frozen['A'];d = z-benchmark
        event = state['init'] != i and positive and state['previous'] > -threshold >= d
        guard = level.S1 <= row.close < level.P
        state['previous'] = d
        payload = dict(lower=float(level.S2));vals = dict(D=d, M=benchmark, z=z)
    payload.update(base=frozen, group=state['group'])
    return event, guard, payload, vals


def ordinary(ctx, i, name, threshold, state, hourly, ablation):
    b = ctx['bars'];row = b.iloc[i];level = ctx['levels'].iloc[i];p = ctx['prefix'].iloc[i]
    event, guard, payload, vals = False, False, {}, dict(W=float(p.W), T=float(p['T']), npos=int(p.npos))
    if name == 'S5-2':
        state['hmm'] = sign_step(state['hmm'], row.close, row.vplus > 0, ablation)
        vals.update(state['hmm'])
        event = row.vplus > 0 and state['hmm']['n'] >= 8 and state['hmm']['pi'] >= threshold
        guard = level.P <= row.close < level.R1
        payload = dict(target=float(level.R1), lower=float(level.S1))
    elif name == 'S5-3':
        previous = ctx['previous_standard'][i]
        event = row.vplus > 0 and previous >= 0 and b.close.iloc[previous] <= level.R1 < row.close
        cell = price_bin(row.close, level.R1, level.A) if level.ready else 0
        fit = state['fit'];guard = fit['valid'] and fit['n'][0,cell] >= 5 and fit['Q'][0,cell] > .0015
        payload = dict(fit=fit, lower=float(level.S1), R1=float(level.R1), A=float(level.A))
        vals.update(cell=cell, fit_valid=fit['valid'], fit_reason=fit['reason'])
    elif name == 'S6-1':
        vals.update(hourly.get(i, dict(J=np.nan, W=np.nan, F=[], B=np.nan)))
        event = row.vplus > 0 and vals['J'] >= threshold;guard = row.close > vals['W']
        payload = dict(lower=float(vals['B']-.25*level.A))
    elif name == 'S6-2':
        t = state['Tarm'] if ablation and state['armed'] else p['T'];d = (p.W-t)/level.A
        ready = i > 0 and b.den.iloc[i-1] == row.den and min(p.npos,ctx['prefix'].npos.iloc[i-1]) >= 6
        if row.vplus > 0 and ready and level.ready:
            if not state['armed'] and d <= 0:
                state.update(armed=True, Tarm=float(p['T']))
            elif state['armed']:
                event = d >= threshold
        guard = row.close < t;payload = dict(lower=float(row.close-level.A),Tarm=state['Tarm']);vals.update(D=float(d),T=float(t))
    return event, guard, payload, vals


def generate(contexts, name, threshold, ablation=False):
    output = {}
    for ticker, ctx in sorted(contexts.items()):
        paper = episodes(ctx['bars'], ticker, ctx) if name == 'S5-3' else []
        hourly = hours(ctx, ablation) if name == 'S6-1' else {}
        day, events, states, state = None, [], [], None
        fits, selections = [], []
        for i, row in ctx['bars'].iterrows():
            if row.den != day:
                day = row.den
                state = dict(hmm={}, armed=False, Tarm=None, used=False, base=None, group=None, previous=np.nan, init=None)
                if name == 'S5-3':
                    state['fit'] = stopping_policy(paper, day, int(threshold), ablation)
                    fit = state['fit']
                    fits.extend(dict(day=day,fit_time=fit['fit_time'],k=k,b=cell,Q=fit['Q'][k,cell],V=fit['V'][k,cell],n=int(fit['n'][k,cell]),valid=fit['valid'],reason=fit['reason']) for k in range(12) for cell in range(4))
                    selections.extend(dict(day=day,fit_time=fit['fit_time'],episode_id='|'.join(identity),label_end=end,rank=rank) for rank,(identity,end) in enumerate(zip(fit['selected_ids'],fit['label_ends'])))
            if name in ('S5-1','S6-3'):
                potential, guard, payload, vals = peer(contexts,ticker,i,name,threshold,state,ablation)
            else:
                potential, guard, payload, vals = ordinary(ctx,i,name,threshold,state,hourly,ablation)
            level = ctx['levels'].iloc[i];potential = bool(potential and level.ready and row.den.weekday() < 5)
            states.append(dict(bar=i,timestamp=row.decision_time,potential=potential,guard=bool(guard),ready=bool(level.ready),**vals))
            if potential and not state['used']:
                state['used'] = True
                events.append(dict(signal_bar=i,signal_time=row.decision_time,name=name,parameter=threshold,eligible=bool(guard),reason='guard_ok' if guard else 'guard_failed',cap_kind='six' if name in ('S5-1','S5-3') else 'daily',cap=row.den+pd.Timedelta(hours=18),ablation=ablation,**payload))
        output[ticker] = dict(events=pd.DataFrame(events),states=pd.DataFrame(states),paper=paper,
                              fits=pd.DataFrame(fits),selected_labels=pd.DataFrame(selections))
    return output
