"""Saved raw-source feature audit. No ETL/generator/strategy/model calls."""
import numpy as np
import pandas as pd
from c104_provenance import selected_digest
from c110_spec import SOURCE_FIELDS, EDGES, source_id

NATIVE = ('bar', 'vremya', 'den', 'decision_time', 'R3', 'A14', 'Vbar20',
          'previous_day_close', 'Wstd', 'zone', 'previous_zone', 'cross_S5',
          'cross_S6', 'source_ready')


def native_raw_columns(raw):
    raw = raw.copy().reset_index(drop=True)
    raw['vremya'] = pd.to_datetime(raw.vremya)
    raw['bar'] = np.arange(len(raw))
    raw['den'] = raw.vremya.dt.normalize()
    raw['decision_time'] = raw.vremya+pd.Timedelta(minutes=10)
    raw['minute'] = raw.vremya.dt.hour*60+raw.vremya.dt.minute
    native = raw.loc[(raw.minute >= 600)&(raw.minute < 1140)&(raw.vremya.dt.weekday < 5)].copy()
    inputs = native[['open', 'high', 'low', 'close', 'volume']].to_numpy(float)
    if not np.isfinite(inputs).all() or (inputs[:, :4] <= 0).any() or (inputs[:, 4] < 0).any():
        raise ValueError('Saved defined native source input corrupt/nonfinite')
    p = ((native.high+native.low)+native.close)/3.
    day = native.groupby('den', sort=True).agg(high=('high', 'max'), low=('low', 'min'),
        close=('close', 'last'), volume=('volume', 'sum'), nbar=('close', 'size'))
    previous = day.close.shift()
    tr = np.fmax(np.fmax(day.high-day.low, abs(day.high-previous)),
                  abs(day.low-previous)).where(previous.notna())
    pivot = (day.high.shift()+day.low.shift()+previous)/3.
    values = dict(R3=day.high.shift()+2*(pivot-day.low.shift()),
        A14=tr.rolling(14).mean().shift(), previous_day_close=previous,
        Vbar20=day.volume.rolling(20).sum().shift()/day.nbar.rolling(20).sum().shift())
    for key, value in values.items():
        native[key] = value.reindex(native.den).to_numpy(float)
    volume = native.volume.groupby(native.den).cumsum()
    native['Wstd'] = (p*native.volume).groupby(native.den).cumsum()/volume.where(volume != 0)
    order = pd.Series(np.arange(len(day)), index=day.index).reindex(native.den).to_numpy()
    for key, defined in (('R3', order >= 1), ('A14', order >= 15),
                         ('Vbar20', order >= 20), ('Wstd', volume.to_numpy() > 0)):
        value = native[key].to_numpy(float)
        if np.isinf(value).any() or (~np.isfinite(value[defined])).any():
            raise ValueError('Saved defined native reduction nonfinite: '+key)
    native['zone'] = native.close >= native.Wstd+.6*native.A14
    native['previous_zone'] = native.zone.shift(fill_value=True)
    native['cross_S5'] = (native.close.shift() <= native.R3)&(native.close > native.R3)
    native['cross_S6'] = native.zone&~native.previous_zone
    ready = np.isfinite(native[['R3', 'A14', 'Vbar20', 'Wstd']]).all(axis=1)
    native['source_ready'] = ready&(native.A14 > 0)&(native.Vbar20 > 0)
    return native.reset_index(drop=True), day, tr


def common_columns(raw, day, tr):
    dates = pd.DatetimeIndex(pd.to_datetime(raw.vremya).dt.normalize().unique())
    previous = day.index.searchsorted(dates, side='left')-1
    a20 = tr.rolling(20, min_periods=20).mean()
    q0 = day.volume.rolling(20, min_periods=20).median()
    result = pd.DataFrame(dict(den=dates))
    for key, values in (('A20', a20), ('Q0', q0)):
        result[key] = [float(values.iloc[i]) if i >= 0 else np.nan for i in previous]
    counts = day.index.searchsorted(dates, side='left')
    result['A20_defined'], result['Q0_defined'] = counts >= 21, counts >= 20
    for key in ('A20', 'Q0'):
        value = result[key].to_numpy(float)
        if np.isinf(value).any() or (~np.isfinite(value[result[key+'_defined']])).any():
            raise ValueError('Saved defined common reduction nonfinite: '+key)
    return result


def equal_frame(saved, expected, columns, label):
    if not set(columns).issubset(saved):
        raise ValueError('Missing source evidence columns: '+label)
    pd.testing.assert_frame_equal(saved[list(columns)].reset_index(drop=True),
        expected[list(columns)].reset_index(drop=True), check_dtype=False, check_exact=True, obj=label)


def audit_events(events, native, common, strategy, ticker):
    volume_multiple = 2 if strategy == 'S5' else 3
    candidate = native.source_ready&native[f'cross_{strategy}']&(native.volume > 0)
    first = native.loc[candidate&(native.volume >= volume_multiple*native.Vbar20)]
    first = first.groupby('den', sort=True).head(1)
    expected_ids = [source_id(strategy, ticker, x) for x in first.decision_time]
    if events.source_id.tolist() != expected_ids:
        raise ValueError('Saved immutable source IDs/quota completeness differs')
    common = common.set_index('den')
    for row, saved in zip(first.itertuples(), events.to_dict('records')):
        c, a = float(row.close), float(row.A14)
        level = float(row.R3 if strategy == 'S5' else row.Wstd+.6*a)
        x = [(c-level)/a, row.volume/row.Vbar20,
             (c-row.previous_day_close)/a, (c-row.Wstd)/a]
        if not np.array_equal(np.asarray(x), np.asarray([saved[f'x{i}'] for i in range(4)])):
            raise ValueError('Saved source-keyed X differs from persisted raw inputs')
        bins = [int(np.searchsorted(edges, value, side='left')) for edges, value in zip(EDGES, x)]
        if not all(isinstance(saved[key], (int, np.integer)) and not isinstance(saved[key], bool)
                   for key in ('bar', 'b0', 'b1', 'b2', 'b3')):
            raise ValueError('Saved source index/bin must be typed integers')
        if bins != [saved[f'b{i}'] for i in range(4)]:
            raise ValueError('Saved source-keyed bins differ from raw features')
        day = common.loc[row.den]
        ready = bool(np.isfinite([day.A20, day.Q0]).all() and day.A20 > 0 and day.Q0 > 0)
        window = 660 <= row.minute < (1070 if strategy == 'S5' else 1020)
        exact = dict(ticker=ticker, strategy=strategy, bar=int(row.bar),
            signal_start=row.vremya, signal_time=row.decision_time,
            signal_date=row.den, source_ready=True, quota_burned=True, common_ready=ready,
            admission_ready=bool(ready and window), L_star=level, A14=a,
            Vbar20=float(row.Vbar20), C=c, volume=float(row.volume), Wstd=float(row.Wstd),
            A20=float(day.A20), Q0=float(day.Q0),
            reason='ready' if ready and window else ('window' if not window else 'NO_FEATURE'))
        for key, value in exact.items():
            if isinstance(value, float) and np.isnan(value) and pd.isna(saved[key]):
                continue
            if isinstance(value, bool) and not isinstance(saved[key], (bool, np.bool_)):
                raise ValueError('Saved source flag must be typed boolean: '+key)
            if saved[key] != value:
                raise ValueError('Saved source field differs: '+key)


def verify_source(tables, metadata, strategy):
    required = {'positions', 'source_native', 'source_common', 'events'}
    if not required.issubset(tables):
        raise ValueError('Missing saved source feature evidence')
    positions = tables['positions']
    tickers = sorted(positions.ticker.unique())
    if len(tickers) != 17:
        raise ValueError('Candidate source evidence must contain all17tickers')
    for key in ('source_native', 'source_common', 'events'):
        if not set(tables[key].ticker).issubset(tickers):
            raise ValueError('Unknown ticker in saved source evidence: '+key)
    raw_by_ticker = {t: part.reset_index(drop=True) for t, part in positions.groupby('ticker', sort=True)}
    digest = selected_digest({t: raw[[x for x in SOURCE_FIELDS if x in raw]]
                              for t, raw in raw_by_ticker.items()})
    if digest != metadata['source_digest']:
        raise ValueError('Saved raw source digest differs from callback input')
    for ticker, raw in raw_by_ticker.items():
        if raw.bar.dtype.kind not in 'iu' or raw.bar.tolist() != list(range(len(raw))) or raw.vremya.duplicated().any():
            raise ValueError('Saved raw bar index incomplete/duplicated')
        native, days, tr = native_raw_columns(raw)
        equal_frame(tables['source_native'].loc[tables['source_native'].ticker == ticker],
                    native, NATIVE, 'native-source replay '+ticker)
        common = common_columns(raw, days, tr)
        equal_frame(tables['source_common'].loc[tables['source_common'].ticker == ticker],
                    common, list(common.columns), 'common-source replay '+ticker)
        events = tables['events'].loc[tables['events'].ticker == ticker].reset_index(drop=True)
        audit_events(events, native, common, strategy, ticker)
    return raw_by_ticker
