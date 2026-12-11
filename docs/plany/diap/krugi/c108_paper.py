"""Sparse counterfactual campaigns; distinct from actual positions/metrics."""
import numpy as np
import pandas as pd
from c108_context import prepare_market, clock_table
from c108_execution import deadline
from c108_spec import parameter_for
from c108_teacher import unit_values


def policy_fields(row, name, parameter=None):
    anchor = row.P if name.startswith('S5') else row.W
    if name.endswith('-1'):
        return dict(anchor=anchor, lower=row.C-row.A, target=anchor,
                    deadline_days=3, eligible=bool(row.C < anchor), paper_eligible=bool(row.C < anchor))
    guard = bool(anchor < row.C < anchor+2*row.A)
    return dict(anchor=anchor, lower=anchor-.5*row.A, target=anchor+2*row.A,
                deadline_days=2, eligible=guard, paper_eligible=guard)


def entry_bar(bars, signal):
    entry = signal+1
    if entry >= len(bars):
        return None
    time, previous = bars.vremya.iloc[entry], bars.vremya.iloc[signal]
    if time < previous+pd.Timedelta(minutes=10):
        raise ValueError('Paper entry open precedes closed signal')
    if time.normalize() != previous.normalize() or time.hour >= 18:
        return None
    if 'zapret_div' in bars and bool(bars.zapret_div.iloc[entry]):
        return None
    return entry


def paper_exit(context, ticker, entry, policy):
    array = context['features'][ticker]
    cap = deadline(int(array['time'][entry].astype('i8')), policy['deadline_days'])
    cap_index = int(array['time'].searchsorted(cap.to_datetime64()))
    limit = min(cap_index, len(array['time'])-1)
    prices = array['close'][entry:limit]
    hits = np.flatnonzero((array['volume'][entry:limit] > 0)&
                         ((prices <= policy['lower'])|(prices >= policy['target'])))
    price_index = entry+int(hits[0])+1 if len(hits) else len(array['time'])
    exit_ = min(price_index, cap_index)
    if exit_ >= len(array['time']):
        return None, cap, 'unfinished'
    return exit_, cap, 'cap' if cap_index <= price_index else 'price'


def sample_base(row, name, policy):
    record = dict(row._asdict())
    record.update(centre_id=name, defined=bool(row.ready), **policy)
    record.update(sample_id=f'{name}|H{policy["deadline_days"]}|{row.ticker}|{pd.Timestamp(row.signal_time).isoformat()}',
        namespace='counterfactual_unit_excess', status='unexecuted', label_end=pd.NaT,
        y_exc=np.nan, nominal=np.nan, rf_cost=np.nan, ticks=None,
        entry_bar=None, exit_bar=None, window_start=None, window_end=None)
    return record


def paper_samples(market, name, parameter=None, *, context=None):
    parameter = parameter_for(name, parameter)
    context = prepare_market(market['bary'], market.get('dni')) if context is None else context
    pool = clock_table(context, relative=False)
    samples, days, ledgers, teachers = [], [], [], {}
    for row in pool.itertuples(index=False):
        policy = policy_fields(row, name, parameter)
        record = sample_base(row, name, policy)
        samples.append(record)
        if not row.ready or not policy['paper_eligible'] or pd.isna(row.signal_bar):
            continue
        bars = context['bars'][row.ticker]
        entry = entry_bar(bars, int(row.signal_bar))
        if entry is None:
            continue
        record.update(entry_bar=entry, status='unfinished')
        exit_, cap, reason = paper_exit(context, row.ticker, entry, policy)
        record.update(cap=cap, exit_reason=reason)
        if exit_ is None:
            ledgers.append(pd.DataFrame([dict(sample_id=record['sample_id'], bar=entry,
                timestamp=bars.vremya.iloc[entry], old_x=0., x=1., delta_x=1., fee=.0005, reason='paper_entry')]))
            continue
        teacher = unit_values(bars, context['calendar'], market['stavka'], entry, exit_, campaign_id=record['sample_id'])
        record.update({key: teacher[key] for key in ('entry_bar', 'exit_bar', 'window_start',
            'window_end', 'label_end', 'y_exc', 'nominal', 'N', 'D', 'rf_cost', 'ticks')})
        teachers[record['sample_id']] = teacher
        record['a'] = float(np.float64(row.A)/np.float64(row.C))
        record['fee_scaled'] = float(np.float64(.001)/np.float64(record['a']))
        if not np.isfinite([record['a'], record['fee_scaled']]).all() or record['a'] <= 0:
            raise ValueError('Invalid defined M1 RETURN unit')
        record['scaled'] = float(np.float64(teacher['y_exc'])/np.float64(record['a']))
        record['ticks'] = str(teacher['ticks'])
        record['status'] = 'closed'
        day = teacher['days'].copy()
        day.insert(0, 'sample_id', record['sample_id'])
        days.append(day)
        ledger = teacher['ledger'].copy()
        ledger.insert(0, 'sample_id', record['sample_id'])
        ledgers.append(ledger)
    sample_frame = pd.DataFrame(samples)
    for key in ('signal_bar', 'entry_bar', 'exit_bar', 'window_start', 'window_end'):
        if key in sample_frame:
            sample_frame[key] = sample_frame[key].astype('Int64')
    return dict(samples=sample_frame,
        paper_days=pd.concat(days, ignore_index=True) if days else pd.DataFrame(),
        paper_ledger=pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame(),
        teachers=teachers, context=context)

