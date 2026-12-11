"""Independent per-stock next-open execution with immutable entry models."""
import copy
import hashlib
import json
import numpy as np
import pandas as pd
from c107_independent_fit import predict_integer


def _score(fit, row):
    if not bool(row['ready']) or not fit or not fit.get('valid') or fit.get('model') is None:
        return None
    bins = [[int(row['b'+str(i)]) for i in range(8)]]
    return predict_integer(fit['model'], bins)[0]


def _day_rows(opportunities, day):
    if isinstance(opportunities, dict):
        return opportunities.get(day, {})
    rows = opportunities.loc[pd.to_datetime(opportunities['day']).dt.normalize() == day]
    return {str(r['ticker']): r for _, r in rows.iterrows()}


def _admitted(name, ticker, row, rows, models, options):
    fit = models.get(int(row['model_year']))
    score = _score(fit, row)
    if score is None or not bool(row['ready']) or not bool(row['eligible']):
        return False
    if name.endswith('-2'):
        return score >= round(float(options.get('parameter') or .65)*100000000)
    if score <= 150000:
        return False
    if name.endswith('-3'):
        if len(rows) != 17 or not all(bool(r['joint_ready']) for r in rows.values()):
            return False
        ordered = sorted(((-_score(fit, r), t) for t, r in rows.items()
                          if bool(r['ready']) and bool(r['eligible']) and _score(fit, r) > 150000))
        k = 17 if options.get('ablation') else int(options.get('parameter') or 3)
        return ticker in [t for _, t in ordered[:k]]
    return True


def _rank_exit(state, ticker, rows):
    if len(rows) != 17 or not all(bool(r['joint_ready']) for r in rows.values()):
        return False
    fit = {'valid': True, 'model': state['snapshot']}
    values = {t: _score(fit, r) for t, r in rows.items()}
    ordered = sorted(values, key=lambda t: (-values[t], t))
    for peer in ordered:
        state['rank_records'].append(dict(clock=pd.Timestamp(rows[peer]['signal_time']),
            ticker=peer, owner=ticker, campaign=state['campaign'],
            fit_id=state['name']+':'+str(state['model_year']), year=state['model_year'],
            score_ticks=str(values[peer]), role='active_snapshot', rank=ordered.index(peer)+1,
            **{'b'+str(i): int(rows[peer]['b'+str(i)]) for i in range(8)}))
    limit = 17 if state['options'].get('ablation') else 8
    return values[ticker] <= 0 or ordered.index(ticker) >= limit


def _fill(state, target, bar, timestamp, reason, ledger):
    old = state['x']
    if old == target:
        return
    ledger.append(dict(bar=bar, timestamp=timestamp, old_x=old, x=target,
                       delta_x=target-old, fee=.0005*abs(target-old), reason=reason,
                       signal_bar=state.get('signal_bar'), campaign=state.get('campaign'),
                       cap=state.get('cap')))
    state['x'] = target
    if not target:
        state['blocked'] = timestamp.normalize()
        state['campaigns'][-1].update(exit_bar=bar, exit_time=timestamp, exit=timestamp,
                                      status='closed', reason=reason)
        state['pending'] = None


def _open(state, raw, i, bans, ledger):
    time = pd.Timestamp(raw['vremya'][i])
    day = time.normalize()
    if state['x'] and time >= state['cap']:
        _fill(state, 0., i, time, 'cap', ledger)
    elif state.get('pending') == 'exit':
        _fill(state, 0., i, time, state['exit_reason'], ledger)
    elif isinstance(state.get('pending'), dict):
        row = state.pop('pending')
        blocked = day in bans or ('zapret_div' in raw and bool(raw['zapret_div'][i]))
        if day != row['day'] or time >= day+pd.Timedelta(hours=18) or blocked:
            return
        state.update(lower=float(row['lower']), target=float(row['target']),
                     signal_bar=int(row['signal_bar']), campaign=len(state['campaigns']),
                     model_year=int(row['model_year']))
        cap_h = day + pd.offsets.BDay(int(row['deadline_days'])) + pd.Timedelta(hours=18)
        cap6 = day + pd.offsets.BDay(6) + pd.Timedelta(hours=10)
        state['cap'] = min(cap_h, cap6)
        snapshot = copy.deepcopy(state['models'][int(row['model_year'])]['model'])
        state['snapshot'] = snapshot
        fingerprint = hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        state['campaigns'].append(dict(entry_bar=i, entry_time=time, exit_bar=None,
                                       entry=time, exit=pd.NaT, status='open',
                                       lower=state['lower'], target=state['target'],
                                       model_year=int(row['model_year']), snapshot_sha=fingerprint,
                                       model_sha256=fingerprint))
        _fill(state, 1., i, time, 'entry', ledger)


def _close(state, raw, i, ticker, opportunities, name):
    time = pd.Timestamp(raw['vremya'][i])
    day = time.normalize()
    if float(raw['volume'][i]) <= 0:
        return
    close = float(raw['close'][i])
    if state['x'] and (close <= state['lower'] or close >= state['target']):
        state.update(pending='exit', exit_reason='price')
    if time.hour != 11 or time.minute != 50:
        return
    rows = _day_rows(opportunities, day)
    row = rows.get(ticker)
    if row is None:
        return
    if state['x']:
        if name.endswith('-3'):
            leave = _rank_exit(state, ticker, rows)
            if leave and not state.get('pending'):
                state.update(pending='exit', exit_reason='rank')
        return
    if day.year < 2015 or day == state.get('blocked') or day.weekday() > 4:
        return
    if _admitted(name, ticker, row, rows, state['models'], state['options']):
        state['pending'] = dict(row, day=day)


def execute(frames, opportunities, models_byyear, name, div_bans=None, *, context=None, ablation=False):
    result = {}
    day_groups = {pd.Timestamp(day).normalize(): {str(r['ticker']): r for _, r in group.iterrows()}
                  for day, group in opportunities.groupby('day', sort=True)}
    for ticker, raw in sorted(frames.items()):
        arrays = {column: raw[column].to_numpy() for column in raw.columns}
        state = dict(x=0., pending=None, blocked=None, campaigns=[], models=models_byyear,
                     options=dict(context or {}, ablation=ablation or bool((context or {}).get('ablation'))),
                     name=name, rank_records=[])
        position = np.zeros(len(raw))
        ledger, decisions = [], []
        bans = {pd.Timestamp(d).normalize() for d in (div_bans or {}).get(ticker, [])}
        for i in range(len(raw)):
            _open(state, arrays, i, bans, ledger)
            position[i] = state['x']
            _close(state, arrays, i, ticker, day_groups, name)
            decisions.append(dict(bar=i, x=state['x'], position=state['x'],
                timestamp=pd.Timestamp(arrays['vremya'][i])+pd.Timedelta(minutes=10),
                pending=bool(state.get('pending'))))
        result[ticker] = dict(position=position, ledger=pd.DataFrame(ledger),
                              campaigns=pd.DataFrame(state['campaigns'], columns=[
                                  'entry_bar', 'entry_time', 'entry', 'exit_bar', 'exit_time', 'exit',
                                  'status', 'lower', 'target', 'model_year', 'snapshot_sha', 'model_sha256', 'reason']),
                              ranks=pd.DataFrame(state['rank_records']),
                              decisions=pd.DataFrame(decisions), states=pd.DataFrame(decisions))
    return result
