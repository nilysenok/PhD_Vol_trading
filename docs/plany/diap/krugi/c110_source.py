"""Own native standard source context and source-first C110 quota stream."""
import numpy as np
import pandas as pd
from c103_inputs import normalize, standard_days
from c110_numeric import bin_features
from c110_spec import source_id

EVENT_COLUMNS = ['source_id', 'ticker', 'strategy', 'bar', 'signal_start',
    'signal_time', 'signal_date', 'source_ready', 'quota_burned', 'common_ready',
    'admission_ready', 'reason', 'L_star', 'A14', 'Vbar20', 'C', 'volume', 'Wstd',
    'A20', 'Q0', *[f'x{i}' for i in range(4)], *[f'b{i}' for i in range(4)]]


def native_context(raw):
    mask = (raw.minute >= 600)&(raw.minute < 1140)&(raw.vremya.dt.weekday < 5)
    standard = raw.loc[mask].copy()
    standard['bar'] = standard.index.to_numpy(dtype=np.int64)
    columns = ['open', 'high', 'low', 'close', 'volume']
    x = standard[columns].to_numpy(float)
    if not np.isfinite(x).all() or (x[:, :4] <= 0).any() or (x[:, 4] < 0).any():
        raise ValueError('Defined native source input corrupt/nonfinite')
    day = standard.groupby('den', sort=True).agg(high=('high', 'max'),
        low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'),
        nbar=('close', 'size'))
    previous = day.close.shift()
    tr = np.fmax(np.fmax(day.high-day.low, (day.high-previous).abs()),
                  (day.low-previous).abs()).where(previous.notna())
    p = (day.high.shift()+day.low.shift()+previous)/3.
    fields = dict(R3=day.high.shift()+2*(p-day.low.shift()),
                  A14=tr.rolling(14).mean().shift(),
                  Vbar20=day.volume.rolling(20).sum().shift()/day.nbar.rolling(20).sum().shift(),
                  previous_day_close=previous)
    for key, values in fields.items():
        standard[key] = values.reindex(standard.den).to_numpy(float)
    numerator = (standard.typical*standard.volume).groupby(standard.den).cumsum()
    denominator = standard.volume.groupby(standard.den).cumsum()
    standard['Wstd'] = numerator/denominator.where(denominator != 0)
    order = pd.Series(np.arange(len(day)), index=day.index).reindex(standard.den).to_numpy()
    for key, expected in (('R3', order >= 1), ('A14', order >= 15),
                          ('Vbar20', order >= 20), ('Wstd', denominator.to_numpy() > 0)):
        value = standard[key].to_numpy(float)
        if np.isinf(value).any() or (~np.isfinite(value[expected])).any():
            raise ValueError('Defined native reduction corrupt/nonfinite: '+key)
    zone = standard.close >= standard.Wstd+.6*standard.A14
    standard['zone'], standard['previous_zone'] = zone, zone.shift(fill_value=True)
    previous_close = standard.close.shift()
    standard['cross_S5'] = (previous_close <= standard.R3)&(standard.close > standard.R3)
    standard['cross_S6'] = zone&~standard.previous_zone
    ready = np.isfinite(standard[['R3', 'A14', 'Vbar20', 'Wstd']]).all(axis=1)
    standard['source_ready'] = ready&(standard.A14 > 0)&(standard.Vbar20 > 0)
    return standard.reset_index(drop=True), day


def prepare(raw, ticker='T', common_days=None):
    bars = normalize(raw)
    native, source_days = native_context(bars)
    dates = pd.DatetimeIndex(bars.den.unique())
    if common_days is None:
        historical = standard_days(bars)
        previous = historical.index.searchsorted(dates, side='left')-1
        days = pd.DataFrame(index=dates, columns=['A20', 'Q0'], dtype=float)
        for key, field in (('A20', 'atr20'), ('Q0', 'vol20')):
            days[key] = [float(historical[field].iloc[j]) if j >= 0 else np.nan for j in previous]
    else:
        days = common_days.copy().rename(columns={'atr20': 'A20', 'vol20': 'Q0'})
        days.index = pd.DatetimeIndex(days.index)
        if not days.index.is_unique:
            raise ValueError('Common date context must be unique')
        days = days.reindex(dates)
    previous_count = source_days.index.searchsorted(dates, side='left')
    for key, count in (('A20_defined', 21), ('Q0_defined', 20)):
        if key not in days:
            days[key] = previous_count >= count
    return dict(bars=bars, ticker=str(ticker), days=days,
                standard=native, source_days=source_days)


def event_features(row, strategy):
    c, a = float(row.close), float(row.A14)
    level = float(row.R3 if strategy == 'S5' else row.Wstd+.6*a)
    x = np.asarray([(c-level)/a, row.volume/row.Vbar20,
                    (c-row.previous_day_close)/a, (c-row.Wstd)/a], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('Defined native source feature nonfinite')
    return level, x


def admission(context, row, strategy):
    day = pd.Timestamp(row.den)
    values = context['days'].reindex([day]).iloc[0]
    a20, q0 = float(values.A20), float(values.Q0)
    if (np.isinf(a20) or np.isinf(q0) or
            (bool(values.A20_defined) and not np.isfinite(a20)) or
            (bool(values.Q0_defined) and not np.isfinite(q0))):
        raise ValueError('Defined common context nonfinite')
    if (np.isfinite(a20) and a20 < 0) or (np.isfinite(q0) and q0 < 0):
        raise ValueError('Defined common context negative')
    ready = bool(np.isfinite(a20) and a20 > 0 and np.isfinite(q0) and q0 > 0)
    end = 1070 if strategy == 'S5' else 1020
    window = 660 <= int(row.minute) < end
    reason = 'ready' if ready and window else ('window' if not window else 'NO_FEATURE')
    return ready, bool(ready and window), reason, a20, q0


def generate(context, strategy):
    if strategy not in ('S5', 'S6'):
        raise ValueError('C110 source strategy must be S5/S6')
    native = context['standard']
    multiple = 2 if strategy == 'S5' else 3
    mask = native.source_ready&native[f'cross_{strategy}']&(native.volume > 0)
    mask &= native.volume >= multiple*native.Vbar20
    first = native.loc[mask].groupby('den', sort=True).head(1)
    rows = []
    for row in first.itertuples():
        level, x = event_features(row, strategy)
        ready, eligible, reason, a20, q0 = admission(context, row, strategy)
        fields = dict(source_id=source_id(strategy, context['ticker'], row.decision_time),
            ticker=context['ticker'], strategy=strategy, bar=int(row.bar),
            signal_start=row.vremya, signal_time=row.decision_time, signal_date=row.den,
            source_ready=True, quota_burned=True, common_ready=ready,
            admission_ready=eligible, reason=reason, L_star=level, A14=float(row.A14),
            Vbar20=float(row.Vbar20), C=float(row.close), volume=float(row.volume),
            Wstd=float(row.Wstd), A20=a20, Q0=q0)
        fields.update({f'x{i}': float(value) for i, value in enumerate(x)})
        fields.update({f'b{i}': int(value) for i, value in enumerate(bin_features(x[None, :])[0])})
        rows.append(fields)
    return dict(events=pd.DataFrame(rows, columns=EVENT_COLUMNS),
                aux=dict(native_state=native.copy()))
