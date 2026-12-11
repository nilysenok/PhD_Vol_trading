"""Saved cash arithmetic audit: no teacher, fitting, ETL or strategy calls."""
import numpy as np
import pandas as pd
from c108_models import target_ticks


def fold(values):
    result = 0.
    for value in values:
        result += float(value)
    return result


def close(left, right, message):
    if not np.isfinite([float(left), float(right)]).all() or abs(float(left)-float(right)) > 1e-12:
        raise ValueError(message)


def check_day(day, raw, entry, exit_, previous_global, rate):
    date = pd.Timestamp(day.den)
    indices = np.flatnonzero(pd.to_datetime(raw.den).eq(date).to_numpy())
    if len(indices):
        x = ((indices >= entry)&(indices < exit_)).astype(float)
        prior = ((indices-1 >= entry)&(indices-1 < exit_)).astype(float)
        old_close = raw.close.to_numpy(float)[np.maximum(indices-1, 0)]
        opens, closes = raw.open.to_numpy(float)[indices], raw.close.to_numpy(float)[indices]
        gap = np.where(prior > 0, prior*np.log(opens/old_close), 0.)
        body = np.where(x > 0, x*np.log(closes/opens), 0.)
        div = raw['div'].to_numpy(float)[indices] if 'div' in raw else np.zeros(len(indices))
        # Match canonical add.reduceat order for one isolated financial day.
        fee = .0005*np.abs(x-prior)
        net = float(np.add.reduce(gap+body+.87*prior*div))-float(np.add.reduce(fee))
        exposure = max(float(np.add.reduce(x))/len(x), float(prior[0]))
    else:
        net, exposure = 0., 0.
    gap_days = 1. if previous_global is None else (date-previous_global).days
    close(day.net, net, 'Saved nominal teacher day differs from isolated unit path')
    close(day.eksp, exposure, 'Saved teacher exposure changed nonlinear max/carry')
    close(day.calendar_gap, gap_days, 'Teacher GLOBAL cal reset')
    close(day.annual_rate, rate, 'Teacher annual nominal rate changed')
    close(day.rf_cost, exposure*((rate/365.)*gap_days), 'Teacher opportunity cost mismatch')
    close(day.excess, net-day.rf_cost, 'Teacher excess subtracts wrong RF/fee')


def check_reductions(record, days):
    n, d = fold(days.net), fold(days.eksp.to_numpy()*days.calendar_gap.to_numpy())
    y = fold(days.excess)
    for key, value in dict(N=n, D=d, nominal=n, y_exc=y, rf_cost=fold(days.rf_cost)).items():
        close(record[key], value, 'Saved paper reduction differs: '+key)
    if int(record['ticks']) != target_ticks([y])[0]:
        raise ValueError('Saved paper UNIT EXCESS ticks changed')
    a = float(np.float64(record['A'])/np.float64(record['C']))
    close(record['a'], a, 'RETURN unit is not known signal ATR/C')
    close(record['fee_scaled'], .001/a, 'RETURN fee predictor changed')
    close(record['scaled'], float(np.float64(y)/np.float64(a)), 'Scaled teacher subtracts fee twice')


def policy_exit(raw, record):
    if not record['ready'] or not record['paper_eligible'] or pd.isna(record['signal_bar']):
        return None, None
    signal = int(record['signal_bar'])
    stamp = pd.Timestamp(record['signal_time'])
    if (pd.Timestamp(raw.vremya.iloc[signal])+pd.Timedelta(minutes=10) != stamp
            or stamp.hour != 12 or stamp.minute or stamp.weekday() >= 5 or raw.volume.iloc[signal] <= 0):
        raise ValueError('Saved paper opportunity is not exact positive weekday11:50')
    entry = signal+1
    if (entry >= len(raw) or pd.Timestamp(raw.vremya.iloc[entry]).normalize() != stamp.normalize()
            or pd.Timestamp(raw.vremya.iloc[entry]).hour >= 18
            or ('zapret_div' in raw and bool(raw.zapret_div.iloc[entry]))):
        return None, None
    anchor = record['P'] if record['centre_id'].startswith('S5') else record['W']
    recovery = record['centre_id'].endswith('-1')
    lower = record['C']-record['A'] if recovery else anchor-.5*record['A']
    target = anchor if recovery else anchor+2*record['A']
    holding = 3 if recovery else 2
    close(record['lower'], lower, 'Paper lower barrier changed')
    close(record['target'], target, 'Paper target barrier changed')
    if int(record['deadline_days']) != holding:
        raise ValueError('Paper holding policy changed')
    date = pd.Timestamp(raw.vremya.iloc[entry]).normalize()
    cap = min(date+pd.offsets.BDay(holding)+pd.Timedelta(hours=18),
              date+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
    times = pd.DatetimeIndex(raw.vremya)
    cap_index = int(times.searchsorted(cap))
    stop = min(cap_index, len(raw)-1)
    prices, volume = raw.close.to_numpy(float)[entry:stop], raw.volume.to_numpy(float)[entry:stop]
    hits = np.flatnonzero((volume > 0)&((prices <= lower)|(prices >= target)))
    exit_ = min(entry+int(hits[0])+1 if len(hits) else len(raw), cap_index)
    return entry, exit_ if exit_ < len(raw) else None


def verify_teacher(tables, name):
    calendar, paper = tables['source_calendar'], tables['paper_campaigns']
    dates = pd.DatetimeIndex(calendar.date)
    positions = tables['positions']
    if not dates.equals(pd.DatetimeIndex(sorted(pd.to_datetime(positions.den).unique()))):
        raise ValueError('Teacher GLOBAL calendar differs from full17 raw dates')
    if not np.array_equal(calendar.cal.to_numpy(float),
            np.r_[1., np.diff(dates.to_numpy()).astype('timedelta64[D]').astype(float)]):
        raise ValueError('Teacher calendar gaps differ from GLOBAL dates')
    frames = {ticker: part.sort_values('bar').reset_index(drop=True) for ticker, part in positions.groupby('ticker')}
    days_by = {key: part.sort_values('den').reset_index(drop=True)
               for key, part in tables['paper_days'].groupby('sample_id')} if len(tables['paper_days']) else {}
    parents = {}
    if paper.sample_id.duplicated().any():
        raise ValueError('Duplicate passive paper ID')
    for record in paper.to_dict('records'):
        raw = frames[record['ticker']]
        expected_entry, expected_exit = policy_exit(raw, record)
        if expected_entry is None:
            if record['status'] != 'unexecuted':
                raise ValueError('Unexecuted paper has a fictitious fill')
        elif record['status'] != ('unfinished' if expected_exit is None else 'closed'):
            raise ValueError('Paper right mark/closed policy status differs')
        if record['status'] != 'closed':
            if pd.notna(record['label_end']) or pd.notna(record['ticks']):
                raise ValueError('Unfinished paper contains invented closed label')
            continue
        entry, exit_ = int(record['entry_bar']), int(record['exit_bar'])
        if entry != expected_entry or exit_ != expected_exit:
            raise ValueError('Saved paper fill differs from fixed passive policy')
        expected_end = pd.Timestamp(raw.vremya.iloc[exit_]).normalize()+pd.Timedelta(days=1)
        if pd.Timestamp(record['label_end']) != expected_end:
            raise ValueError('Closed paper label availability is not teacher-end+1day')
        days = days_by[record['sample_id']]
        expected_dates = dates[(dates >= pd.Timestamp(raw.vremya.iloc[entry]).normalize())&(dates < expected_end)]
        if not pd.DatetimeIndex(days.den).equals(expected_dates):
            raise ValueError('Saved teacher omitted missing-own GLOBAL financial dates')
        for day in days.itertuples(index=False):
            k = int(dates.get_loc(pd.Timestamp(day.den)))
            check_day(day, raw, entry, exit_, dates[k-1] if k else None, float(calendar.annual_rate.iloc[k]))
        check_reductions(record, days)
        parents[record['sample_id']] = (record, days)
    verify_nodes(tables, parents)


def verify_nodes(tables, parents):
    nodes, exits = tables['continuation_nodes'], tables['continuation_exit_days']
    if nodes.empty:
        return
    if nodes.sample_id.duplicated().any():
        raise ValueError('Duplicate passive continuation node')
    groups = {key: frame for key, frame in exits.groupby('sample_id')}
    frames = {ticker: part.sort_values('bar').reset_index(drop=True)
              for ticker, part in tables['positions'].groupby('ticker')}
    calendar = tables['source_calendar']
    dates = pd.DatetimeIndex(calendar.date)
    for node in nodes.to_dict('records'):
        record, parent = parents[node['paper_id']]
        changed = groups[node['sample_id']]
        if len(changed) != 1 or pd.Timestamp(node['label_end']) != pd.Timestamp(record['label_end']):
            raise ValueError('Node availability/EXIT-day compact evidence mismatch')
        days = parent.copy()
        date = pd.Timestamp(changed.den.iloc[0])
        raw = frames[record['ticker']]
        k = int(dates.get_loc(date))
        check_day(next(changed.itertuples(index=False)), raw, int(record['entry_bar']),
            int(node['exit_next_bar']), dates[k-1] if k else None, float(calendar.annual_rate.iloc[k]))
        for column in ('net', 'eksp', 'rf_cost', 'excess'):
            days.loc[days.den == date, column] = float(changed[column].iloc[0])
            days.loc[days.den > date, column] = 0.
        y_exit = fold(days.excess)
        y_cont = float(np.float64(record['y_exc'])-np.float64(y_exit))
        close(node['y_keep'], record['y_exc'], 'KEEP changed original investment')
        close(node['y_exit'], y_exit, 'EXIT changed common past/horizon')
        close(node['y_cont'], y_cont, 'Paired CONT is not KEEP minus EXIT')
        if int(node['cont_ticks']) != target_ticks([y_cont])[0]:
            raise ValueError('Paired target tick changed')
