"""Saved-only isolated label/compact-window audit; no fits or external ETL."""
import numpy as np
import pandas as pd
from c107_teacher import unit_excess
from c107_saved_models import decimal


def close(left, right, message):
    if not np.isfinite([float(left), float(right)]).all() or abs(float(left)-float(right)) > 1e-12:
        raise ValueError(message)


def expected_exit(raw, entry, lower, target, days):
    date = pd.Timestamp(raw.vremya.iloc[entry]).normalize()
    cap = min(date+pd.offsets.BDay(int(days))+pd.Timedelta(hours=18),
              date+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
    times = raw.vremya.to_numpy(dtype='datetime64[ns]')
    cap_index = int(times.searchsorted(cap.to_datetime64()))
    end = min(cap_index, len(raw)-1)
    prices = raw.close.to_numpy(float)[entry:end]
    volume = raw.volume.to_numpy(float)[entry:end]
    hit = np.flatnonzero((volume > 0)&((prices <= lower)|(prices >= target)))
    price_index = entry+int(hit[0])+1 if len(hit) else len(raw)
    result = min(cap_index, price_index)
    return result if result < len(raw) else None


def expected_entry(raw, row):
    if not row.ready or not row.paper_eligible or pd.isna(row.signal_bar):
        return None
    signal = int(row.signal_bar)
    time = pd.Timestamp(row.signal_time)
    if (signal < 0 or signal >= len(raw) or raw.volume.iloc[signal] <= 0
            or pd.Timestamp(raw.vremya.iloc[signal])+pd.Timedelta(minutes=10) != time
            or time.hour != 12 or time.minute != 0):
        raise ValueError('Paper clock does not correspond to positive own11:50 bar')
    entry = signal+1
    if entry >= len(raw):
        return None
    fill = pd.Timestamp(raw.vremya.iloc[entry])
    if fill < time:
        raise ValueError('Paper entry precedes causal clock')
    if fill.normalize() != time.normalize() or fill.hour >= 18:
        return None
    if 'zapret_div' in raw and bool(raw.zapret_div.iloc[entry]):
        return None
    return entry


def check_day_components(recorded, expected):
    recorded = recorded.sort_values('den').reset_index(drop=True)
    expected = expected[expected.own_day].sort_values('den').reset_index(drop=True)
    if not pd.to_datetime(recorded.den).equals(pd.to_datetime(expected.den)):
        raise ValueError('Compact teacher day inventory differs from full own-day context')
    for column in ('net', 'eksp', 'calendar_gap', 'annual_rate', 'rf_unit', 'rf_cost',
                   'excess', 'price_gap', 'price_body', 'dividend', 'fee'):
        if column in expected and column in recorded:
            if not np.allclose(recorded[column].to_numpy(float), expected[column].to_numpy(float), rtol=0, atol=1e-12):
                raise ValueError('Stored unit-excess day component differs: '+column)


def verify_teacher(tables, name):
    positions, calendar, paper = tables['positions'], tables['source_calendar'], tables['paper_campaigns']
    dates = pd.DatetimeIndex(calendar.date)
    rates = pd.Series(calendar.annual_rate.to_numpy(float), index=dates)
    if not dates.equals(pd.DatetimeIndex(sorted(pd.to_datetime(positions.den).unique()))):
        raise ValueError('Teacher GLOBAL calendar differs from full17 raw dates')
    gaps = np.r_[1., np.diff(dates.to_numpy()).astype('timedelta64[D]').astype(float)]
    if not np.array_equal(calendar.cal.to_numpy(float), gaps):
        raise ValueError('Teacher reset or changed GLOBAL calendar gaps')
    frames = {ticker: part.sort_values('bar').reset_index(drop=True) for ticker, part in positions.groupby('ticker')}
    day_indices = tables['paper_days'].groupby('sample_id', sort=False).indices if not tables['paper_days'].empty else {}
    if len(frames) != 17 or paper.sample_id.duplicated().any():
        raise ValueError('Teacher source ticker/sample inventory invalid')
    for row in paper.itertuples(index=False):
        if row.ticker not in frames or row.centre_id != name:
            raise ValueError('Paper centre/ticker identity differs from callback')
        expected_id = f'{name}|H{int(row.deadline_days)}|{row.ticker}|{pd.Timestamp(row.signal_time).isoformat()}'
        if row.sample_id != expected_id or bool(row.defined) != bool(row.ready):
            raise ValueError('Paper stable ID/defined-state mismatch')
        raw = frames[row.ticker]
        entry = expected_entry(raw, row)
        if entry is None:
            if row.status != 'unexecuted' or pd.notna(row.label_end) or pd.notna(row.ticks):
                raise ValueError('Unexecuted paper action contains invented closed outcome')
            continue
        exit_ = expected_exit(raw, entry, float(row.lower), float(row.target), int(row.deadline_days))
        if int(row.entry_bar) != entry:
            raise ValueError('Paper entry is not next existing own open')
        if exit_ is None:
            if row.status != 'unfinished' or pd.notna(row.label_end) or pd.notna(row.ticks):
                raise ValueError('Right-mark/pending action masquerades as closed label')
            continue
        if row.status != 'closed' or int(row.exit_bar) != exit_:
            raise ValueError('Paper close does not follow frozen price/cap policy')
        teacher = unit_excess(raw, dates, rates, entry, exit_, campaign_id=row.sample_id)
        if (pd.Timestamp(row.label_end) != teacher['label_end'] or decimal(row.ticks) != teacher['ticks']
                or bool(row.y_exc > 0) != bool(teacher['y_exc'] > 0)):
            raise ValueError('Paper availability/target ticks/profit class mismatch')
        for field in ('y_exc', 'nominal', 'rf_cost'):
            close(getattr(row, field), teacher[field], 'Paper teacher '+field+' differs from canonical isolated book')
        if int(row.window_start) != teacher['window_start'] or int(row.window_end) != teacher['window_end']:
            raise ValueError('Paper compact window omitted entry/exit-day context')
        day = tables['paper_days'].iloc[day_indices.get(row.sample_id, np.array([], dtype=int))]
        check_day_components(day, teacher['days'])
