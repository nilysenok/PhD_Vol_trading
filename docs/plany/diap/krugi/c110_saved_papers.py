"""Saved whole-paper financial witness reconciliation, no decisions or fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from c110_persistence import exact_string
from c110_spec import deadline


def finance():
    folder = str(Path(__file__).resolve().parents[4]/'scripts/diap')
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import c_ispolnenie as implementation
    return implementation


def groups(table, keys):
    if not set(keys).issubset(table) or table.duplicated(keys).any():
        raise ValueError('Missing/duplicate saved compound paper keys')
    return table.groupby('sample_id', sort=False).indices


def numeric_equal(saved, expected, label):
    left, right = np.asarray(saved, dtype=float), np.asarray(expected, dtype=float)
    if left.shape != right.shape or not np.array_equal(left, right, equal_nan=True):
        raise ValueError('Saved financial witness differs: '+label)


def membership_days(raw, entry, exit_):
    """Reduce ONLY recorded unit-ledger membership, not a trading policy."""
    times = pd.DatetimeIndex(raw.vremya)
    first, last = times[entry].normalize(), times[exit_].normalize()
    start = max(0, int(times.searchsorted(first))-1)
    end = int(times.searchsorted(last+pd.Timedelta(days=1)))
    local = raw.iloc[start:end].copy().reset_index(drop=True)
    local['den'] = pd.to_datetime(local.vremya).dt.normalize()
    membership = np.zeros(len(local), dtype=float)
    membership[entry-start:exit_-start] = 1.
    implementation = finance()
    days = implementation.v_dni(local, membership).set_index('den')
    previous = np.r_[0., membership[:-1]]
    o, c = local.open.to_numpy(float), local.close.to_numpy(float)
    prior = np.r_[np.nan, c[:-1]]
    dividend = local['div'].to_numpy(float) if 'div' in local else np.zeros(len(local))
    with np.errstate(divide='ignore', invalid='ignore'):
        components = dict(price_gap=np.where(previous != 0, previous*np.log(o/prior), 0.),
            price_body=np.where(membership != 0, membership*np.log(c/o), 0.),
            dividend=previous*implementation.NALOG_K*dividend,
            fee=implementation.KOMISSIYA*np.abs(membership-previous))
    dates = local.den.to_numpy()
    first = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    for key, values in components.items():
        days[key] = np.add.reduceat(values, first)
    return days, start, end


def expected_fills(event, raw):
    if pd.Timestamp(event['signal_date']) < pd.Timestamp('2014-01-01') or not event['admission_ready']:
        return None, None, None
    entry = int(event['bar'])+1
    if entry >= len(raw):
        return None, None, None
    stamp = pd.Timestamp(raw.vremya.iloc[entry])
    if (stamp < pd.Timestamp(event['signal_time']) or stamp.normalize() != pd.Timestamp(event['signal_date'])
            or stamp.hour >= 18 or ('zapret_div' in raw and bool(raw.zapret_div.iloc[entry]))):
        return None, None, None
    cap = deadline(stamp, event['strategy'])
    exit_ = int(pd.DatetimeIndex(raw.vremya).searchsorted(cap))
    return entry, exit_ if exit_ < len(raw) else None, cap


def ledger_link(ledger, sample, raw, entry, exit_):
    expected_bars = [] if entry is None else [entry] if exit_ is None else [entry, exit_]
    if ledger.bar.tolist() != expected_bars:
        raise ValueError('Saved whole-paper ledger fill IDs differ')
    if expected_bars:
        if pd.to_datetime(ledger.timestamp).tolist() != [pd.Timestamp(raw.vremya.iloc[i]) for i in expected_bars]:
            raise ValueError('Saved whole-paper ledger price-time basis differs')
        numeric_equal(ledger.old_x, [0.] if exit_ is None else [0., 1.], 'paper old units')
        numeric_equal(ledger.x, [1.] if exit_ is None else [1., 0.], 'paper units')
        numeric_equal(ledger.delta_x, [1.] if exit_ is None else [1., -1.], 'paper changes')
        numeric_equal(ledger.fee, [.0005]*len(expected_bars), 'paper fees')
    status = 'unexecuted' if entry is None else 'unfinished' if exit_ is None else 'closed'
    if sample['status'] != status:
        raise ValueError('Saved paper censoring/status differs')
    for key, value in (('entry_bar', entry), ('exit_bar', exit_)):
        if (value is None and not pd.isna(sample[key])) or (value is not None and sample[key] != value):
            raise ValueError('Saved paper recorded membership differs')


def day_link(days, sample, raw, calendar, rates, entry, exit_):
    financial, start, end = membership_days(raw, entry, exit_)
    first = pd.Timestamp(raw.vremya.iloc[entry]).normalize()
    last = pd.Timestamp(raw.vremya.iloc[exit_]).normalize()
    span = calendar[(calendar >= first)&(calendar <= last)]
    if pd.to_datetime(days.den).tolist() != list(span):
        raise ValueError('Saved whole financial-day coverage differs')
    if sample['window_start'] != start or sample['window_end'] != end:
        raise ValueError('Saved paper financial window context differs')
    expected = financial.reindex(span).fillna(0.)
    for key in ('net', 'eksp', 'vhody', 'oborot', 'komissiya', 'price_gap', 'price_body', 'dividend', 'fee'):
        numeric_equal(days[key], expected[key], 'paper canonical '+key)
    for key, values in (('active', expected.eksp.to_numpy(float) > 0),
                       ('win', (expected.net.to_numpy(float) > 0)&(expected.eksp.to_numpy(float) > 0)),
                       ('own_day', span.isin(financial.index))):
        if days[key].dtype != bool or not np.array_equal(days[key].to_numpy(), values):
            raise ValueError('Saved paper membership flag differs: '+key)
    indices = calendar.searchsorted(span)
    gaps = np.ones(len(span), dtype=float)
    for i, index in enumerate(indices):
        if index:
            gaps[i] = (calendar[index]-calendar[index-1])/pd.Timedelta(days=1)
    annual = rates.reindex(span).to_numpy(float)
    numeric_equal(days.calendar_gap, gaps, 'global calendar gaps')
    numeric_equal(days.annual_rate, annual, 'true effective annual rate')
    rf = (annual/365.)*gaps
    cost = expected.eksp.to_numpy(float)*rf
    excess = expected.net.to_numpy(float)-cost
    for key, values in (('rf_unit', rf), ('rf_cost', cost), ('excess', excess)):
        numeric_equal(days[key], values, 'paper '+key)
    utility = ((expected.net.to_numpy(float) > 0)&(expected.eksp.to_numpy(float) > 0)).astype(int)*2
    utility -= (expected.eksp.to_numpy(float) > 0).astype(int)
    numeric_equal(days.utility, utility, 'signed nominal day utility')
    label = pd.Timestamp(last)+pd.Timedelta(days=1)
    if pd.Timestamp(sample['label_end']) != label:
        raise ValueError('Saved whole-label availability differs')
    fold = lambda x: sum(float(v) for v in x)
    numeric_equal([sample['y_exc'], sample['nominal'], sample['rf_cost']],
                  [fold(excess), fold(expected.net), fold(cost)], 'whole label sums')
    tick = int(round(float(np.float64(sample['y_exc'])/np.float64(1e-8))))
    if exact_string(sample['ticks']) != tick or exact_string(sample['utility']) != int(sum(utility)):
        raise ValueError('Saved RETURN/utility exact ticks differ')
    if exact_string(sample['utility_ticks']) != 1000000*int(sum(utility)):
        raise ValueError('Saved utility precision differs')


def verify_papers(tables, raw_by_ticker):
    required = {'samples', 'paper_days', 'paper_ledger', 'rate'}
    if not required.issubset(tables):
        raise ValueError('Missing whole paper/day/ledger evidence')
    samples, days, ledger = tables['samples'], tables['paper_days'], tables['paper_ledger']
    events = tables['events'].set_index('source_id', drop=False)
    if samples.sample_id.duplicated().any() or samples.sample_id.tolist() != list(events.index):
        raise ValueError('Paper IDs must exactly alias immutable source IDs, never clones')
    day_index, ledger_index = groups(days, ['sample_id', 'den']), groups(ledger, ['sample_id', 'bar'])
    if not set(day_index).issubset(events.index) or not set(ledger_index).issubset(events.index):
        raise ValueError('Saved orphan paper/day/ledger ID')
    calendar = pd.DatetimeIndex(sorted({d for raw in raw_by_ticker.values()
                                      for d in pd.to_datetime(raw.vremya).dt.normalize()}))
    rate = tables['rate']
    rates = pd.Series(rate.rate.to_numpy(float), index=pd.DatetimeIndex(rate.date))
    for sample in samples.to_dict('records'):
        event = events.loc[sample['sample_id']].to_dict()
        for key in ('source_id', 'ticker', 'strategy', 'bar', 'signal_start', 'signal_time', 'signal_date',
                    *[f'x{i}' for i in range(4)], *[f'b{i}' for i in range(4)]):
            if sample[key] != event[key]:
                raise ValueError('Saved paper differs from source feature/ID: '+key)
        raw = raw_by_ticker[event['ticker']]
        entry, exit_, cap = expected_fills(event, raw)
        saved_ledger = ledger.iloc[ledger_index.get(sample['sample_id'], [])]
        ledger_link(saved_ledger, sample, raw, entry, exit_)
        saved_days = days.iloc[day_index.get(sample['sample_id'], [])]
        if entry is None or exit_ is None:
            if len(saved_days) or any(not pd.isna(sample[k]) for k in ('label_end', 'y_exc', 'ticks', 'utility')):
                raise ValueError('Unexecuted/right-mark paper cannot be closed zero label')
        else:
            if pd.Timestamp(sample['cap']) != cap:
                raise ValueError('Saved B0 calendar instruction differs')
            day_link(saved_days, sample, raw, calendar, rates, entry, exit_)
    return samples
