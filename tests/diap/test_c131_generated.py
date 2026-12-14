"""Fixture-only C131 CHECK: no new author/own strategy or archive execution."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / 'docs/plany/diap/krugi'),
               str(Path(__file__).resolve().parents[2] / 'scripts/diap')]
from c131_generated import demo, raw, schedule, signs, TICKERS


@pytest.fixture(scope='module', params=['cash', 'positive'])
def sample(request):
    return request.param, demo(request.param)


def test_contract_and_canonical_raw(sample):
    kind, (full, standard, original, descriptors) = sample
    assert set(descriptors) == {'S5', 'S6'}
    assert all(x['razmer'] == 1 for x in descriptors.values())
    for market in (full, standard, original):
        assert set(market['bary']) == set(TICKERS) and len(TICKERS) == 17
        assert set(market['dni'].year) == set(range(2014, 2022))
        assert market['stavka'].notna().all()
        for ticker, frame in market['bary'].items():
            assert frame.vremya.is_unique and frame.vremya.is_monotonic_increasing
            assert frame.vremya.dt.tz is None
            assert frame.vremya.min() >= pd.Timestamp('2014-01-01')
            assert frame.vremya.max() < pd.Timestamp('2021-12-31')
            assert np.isfinite(frame[['open','high','low','close','volume']]).all().all()
            assert (frame[['open','high','low','close']] > 0).all().all()
            assert (frame.low <= frame[['open','close']].min(axis=1)).all()
            assert (frame.high >= frame[['open','close']].max(axis=1)).all()
            assert (frame.volume > 0).all() and frame.zapret_div.dtype == bool
            assert {'decision_time','typical','vplus','minute'} <= set(full['bary'][ticker])
    if kind == 'cash':
        assert all(b.close.nunique() == 1 and (b.open == b.close).all() for b in full['bary'].values())


def _votes(frame, day):
    past = sorted(d for d in frame.vremya.dt.normalize().unique() if d < day)[-4:][::-1]
    result = []
    for j, hour in ((0,13),(0,14),(0,15),(1,13),(1,14),(1,15),(2,14),(3,14)):
        start = pd.Timestamp(past[j]) + pd.Timedelta(hours=hour)
        part = frame.loc[(frame.vremya >= start) & (frame.vremya < start + pd.Timedelta(hours=1))]
        assert list(part.vremya) == list(pd.date_range(start, periods=6, freq='10min'))
        assert (part.volume > 0).all()
        result.append(bool(part.close.iloc[-1] > part.open.iloc[0]))
    b = result
    return tuple(map(bool, (b[1] and b[4], b[0] and b[3], b[2] and b[5], b[6] and b[7])))


def test_full_anchor_windows_and_both_directional_disagreements():
    frame = raw('AFLT', 'positive')
    observed = set()
    for day, state in schedule().items():
        if state is None or state[1] != 4:
            continue
        actual = _votes(frame, day)
        assert actual == tuple(map(bool, signs(state[0])))
        observed.add(actual)
    for other in (1, 2, 3):
        assert any(v[0] and not v[other] for v in observed)
        assert any(not v[0] and v[other] for v in observed)
    assert any(not v[0] for v in observed)  # BASE accepts this same complete anchor.


def _levels(frame):
    frame = frame.copy()
    frame['den'] = frame.vremya.dt.normalize()
    daily = frame.groupby('den').agg(high=('high','max'), low=('low','min'),
        close=('close','last'), volume=('volume','sum'), count=('volume','size'))
    previous = daily.close.shift()
    tr = pd.concat([daily.high-daily.low, (daily.high-previous).abs(),
                    (daily.low-previous).abs()], axis=1).max(axis=1).where(previous.notna())
    daily['a14'] = tr.rolling(14).mean().shift()
    daily['v20'] = daily.volume.rolling(20).sum().shift() / daily['count'].rolling(20).sum().shift()
    typical = (frame.high+frame.low+frame.close)/3.
    frame['w'] = (typical*frame.volume).groupby(frame.den).cumsum()/frame.volume.groupby(frame.den).cumsum()
    frame['a14'] = frame.den.map(daily.a14)
    frame['v20'] = frame.den.map(daily.v20)
    return frame


def test_positive_real_discount_entry_cap_and_evening_witnesses():
    frame = _levels(raw('AFLT', 'positive'))
    upper = frame.w + .6*frame.a14
    lower = frame.w - .6*frame.a14
    up, down = frame.close >= upper, frame.close <= lower
    crossing = up & ~up.shift(fill_value=False)
    negative = down & ~down.shift(fill_value=False)
    minute = frame.vremya.dt.hour*60 + frame.vremya.dt.minute
    eligible = minute.between(660, 1019) & (frame.volume >= 3*frame.v20)
    for year in range(2015, 2022):
        targets = [d for d,s in schedule().items() if d.year == year and s[1] == 4]
        assert targets
        for day in targets:
            part = frame.loc[frame.den == day]
            exact = part.loc[part.vremya == day + pd.Timedelta(hours=13,minutes=50)].iloc[0]
            assert exact.a14 > 0 and exact.close <= exact.w - .6*exact.a14
            hourly = part.loc[part.vremya.dt.minute == 50]
            assert (hourly.loc[hourly.vremya.dt.hour < 13, 'close'] >
                    hourly.loc[hourly.vremya.dt.hour < 13, 'w'] - .6*hourly.loc[hourly.vremya.dt.hour < 13, 'a14']).all()
            for time in ('14:00', '15:00', '17:40', '18:20'):
                assert (part.vremya == pd.Timestamp(f'{day.date()} {time}')).any()
            mask = eligible & (frame.den == day)
            signed = frame.loc[mask & crossing, 'volume'].sum() - frame.loc[mask & negative, 'volume'].sum()
            assert signed > 0  # C118:S6-1 A>0 at the genuine 17:40 close.
            buy = part.loc[part.vremya == day + pd.Timedelta(hours=14), 'open'].iloc[0]
            sell = part.loc[part.vremya == day + pd.Timedelta(hours=15), 'open'].iloc[0]
            assert 0 < buy < sell  # Available positive daytime execution witness.


def test_independent_mutable_returns(sample):
    _, (full, standard, original, descriptors) = sample
    first = TICKERS[0]
    assert not np.shares_memory(full['bary'][first].close.to_numpy(), standard['bary'][first].close.to_numpy())
    assert not np.shares_memory(standard['bary'][first].close.to_numpy(), original['bary'][first].close.to_numpy())
    assert descriptors['S5'] is not descriptors['S6']


@pytest.mark.parametrize('bad', ['POSITIVE', '', None, True])
def test_unknown_kind(bad):
    with pytest.raises(ValueError):
        demo(bad)


def test_determinism():
    pd.testing.assert_frame_equal(raw('AFLT','positive'), raw('AFLT','positive'))


def test_cash_has_no_discount_or_crossing_witness():
    frame = _levels(raw('AFLT', 'cash'))
    known = frame.a14.notna()
    assert (frame.loc[known, 'a14'] > 0).all()
    assert (frame.loc[known, 'close'] > frame.loc[known, 'w'] - .6*frame.loc[known, 'a14']).all()
    assert (frame.loc[known, 'close'] < frame.loc[known, 'w'] + .6*frame.loc[known, 'a14']).all()
