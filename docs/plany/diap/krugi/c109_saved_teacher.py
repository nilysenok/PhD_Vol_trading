"""Saved raw-array/isolated day teacher checks; no ETL, forecasts or strategy."""
import numpy as np
import pandas as pd
from c107_saved_models import decimal
from c107_saved_teacher import expected_entry, close, check_day_components
from c109_teacher import unit_excess

DAY_FIELDS = {'sample_id', 'den', 'net', 'eksp', 'calendar_gap', 'annual_rate', 'rf_unit',
              'rf_cost', 'excess', 'price_gap', 'price_body', 'dividend', 'fee', 'own_day', 'active', 'win', 'u'}


def observed_arrays(raw):
    return dict(time=raw.vremya.to_numpy(dtype='datetime64[ns]'),
                close=raw.close.to_numpy(dtype=float), volume=raw.volume.to_numpy())


def expected_exit(array, entry, lower, target, days):
    date = pd.Timestamp(array['time'][entry]).normalize()
    cap = min(date+pd.offsets.BDay(int(days))+pd.Timedelta(hours=18),
              date+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
    cap_index = int(array['time'].searchsorted(cap.to_datetime64()))
    end = min(cap_index, len(array['time'])-1)
    price, volume = array['close'][entry:end], array['volume'][entry:end]
    hits = np.flatnonzero((volume > 0)&((price <= lower)|(price >= target)))
    price_index = entry+int(hits[0])+1 if len(hits) else len(array['time'])
    result = min(cap_index, price_index)
    return result if result < len(array['time']) else None


def frozen_policy(row, name):
    anchor = row.P if name.startswith('S5') else row.W
    if name.endswith('-3'):
        lower, target, days = anchor-.5*row.A, anchor+2*row.A, 2
        guard = bool(anchor < row.C < target)
    else:
        lower, target, days = row.C-row.A, anchor, 3
        guard = bool(row.C < anchor)
    if (int(row.deadline_days) != days or bool(row.eligible) != guard or bool(row.paper_eligible) != guard
            or not np.array_equal(np.asarray([row.anchor, row.lower, row.target], float),
                                  np.asarray([anchor, lower, target], float), equal_nan=True)):
        raise ValueError('Paper frozen price policy/guard differs from C109')


def paper_flow(ledger, raw, entry, exit_):
    expected = [] if entry is None else [(entry, 0., 1., 'paper_entry')]
    if exit_ is not None:
        expected.append((exit_, 1., 0., 'paper_exit'))
    if len(ledger) != len(expected):
        raise ValueError('Paper entry/exit flow journal incomplete or invented')
    for row, (bar, old, target, reason) in zip(ledger.itertuples(index=False), expected):
        if (int(row.bar) != bar or pd.Timestamp(row.timestamp) != pd.Timestamp(raw.vremya.iloc[bar])
                or row.old_x != old or row.x != target or row.delta_x != target-old
                or row.fee != .0005 or row.reason != reason):
            raise ValueError('Isolated paper flow sizes/timestamps/fees differ')


def day_utility(recorded, expected):
    if not DAY_FIELDS.issubset(recorded):
        raise ValueError('Paper day schema omitted financial/utility evidence')
    check_day_components(recorded, expected)
    recorded = recorded.sort_values('den').reset_index(drop=True)
    expected = expected[expected.own_day].sort_values('den').reset_index(drop=True)
    for column in ('active', 'win', 'u', 'own_day'):
        if not np.array_equal(recorded[column].to_numpy(), expected[column].to_numpy()):
            raise ValueError('Original-date nominal activity/win/utility differs')


def verify_row(row, name, raw, array, dates, rates, days, ledger):
    frozen_policy(row, name)
    expected_id = f'C109|{name}|H{int(row.deadline_days)}|{row.ticker}|{pd.Timestamp(row.signal_time).isoformat()}'
    if (row.sample_id != expected_id or bool(row.defined) != bool(row.ready)
            or row.namespace != 'c109_counterfactual_unit_excess_and_day_utility'):
        raise ValueError('Paper centre/stable ID/namespace/defined state differs')
    entry = expected_entry(raw, row)
    exit_ = None if entry is None else expected_exit(array, entry, float(row.lower), float(row.target), int(row.deadline_days))
    paper_flow(ledger, raw, entry, exit_)
    if entry is None or exit_ is None:
        expected_status = 'unexecuted' if entry is None else 'unfinished'
        fields = ('label_end', 'ticks', 'U', 'U_ticks', 'y_exc', 'nominal', 'rf_cost',
                  'exit_bar', 'window_start', 'window_end')
        if row.status != expected_status or any(pd.notna(getattr(row, field)) for field in fields) or len(days):
            raise ValueError('Unexecuted/right-mark paper invents closed label/day outcome')
        if (entry is None and pd.notna(row.entry_bar)) or (entry is not None and int(row.entry_bar) != entry):
            raise ValueError('Unclosed paper entry differs from observed next open')
        return
    if row.status != 'closed' or int(row.entry_bar) != entry or int(row.exit_bar) != exit_:
        raise ValueError('Paper entry/exit does not follow observed price/cap policy')
    teacher = unit_excess(raw, dates, rates, entry, exit_, campaign_id=row.sample_id)
    if (pd.Timestamp(row.label_end) != teacher['label_end'] or decimal(row.ticks) != teacher['ticks']
            or decimal(row.U) != teacher['U'] or decimal(row.U_ticks) != teacher['U_ticks']):
        raise ValueError('Paper whole availability/EXCESS/U ticks differ')
    for field in ('y_exc', 'nominal', 'rf_cost'):
        close(getattr(row, field), teacher[field], 'C109 paper teacher '+field+' differs')
    if int(row.window_start) != teacher['window_start'] or int(row.window_end) != teacher['window_end']:
        raise ValueError('Paper compact window omitted original financial-day context')
    day_utility(days, teacher['days'])


def verify_teacher(tables, name):
    positions, calendar, paper = tables['positions'], tables['source_calendar'], tables['paper_campaigns']
    dates = pd.DatetimeIndex(calendar.date)
    if not dates.equals(pd.DatetimeIndex(sorted(pd.to_datetime(positions.den).unique()))):
        raise ValueError('Teacher GLOBAL calendar differs from full17 raw dates')
    gaps = np.r_[1., np.diff(dates.to_numpy()).astype('timedelta64[D]').astype(float)]
    if not np.array_equal(calendar.cal.to_numpy(float), gaps):
        raise ValueError('Teacher reset GLOBAL calendar gap on a paper entry')
    rates = pd.Series(calendar.annual_rate.to_numpy(float), index=dates)
    frames = {ticker: part.sort_values('bar').reset_index(drop=True) for ticker, part in positions.groupby('ticker')}
    arrays = {ticker: observed_arrays(raw) for ticker, raw in frames.items()}
    if len(frames) != 17 or paper.sample_id.duplicated().any() or paper.centre_id.ne(name).any():
        raise ValueError('Paper centre/ticker/identity coverage invalid')
    indices = {key: tables[key].groupby('sample_id', sort=False).indices if len(tables[key]) else {}
               for key in ('paper_days', 'paper_ledger')}
    identities = set(paper.sample_id)
    if any(not set(mapping).issubset(identities) for mapping in indices.values()):
        raise ValueError('Orphan financial paper day/flow records')
    for row in paper.itertuples(index=False):
        if row.ticker not in frames:
            raise ValueError('Paper ticker absent from selected raw source')
        parts = {key: tables[key].iloc[indices[key].get(row.sample_id, np.array([], dtype=int))]
                 for key in indices}
        verify_row(row, name, frames[row.ticker], arrays[row.ticker], dates, rates,
                   parts['paper_days'], parts['paper_ledger'])
