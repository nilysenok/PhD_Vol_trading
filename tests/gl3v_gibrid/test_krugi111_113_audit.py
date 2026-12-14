import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit111',Path('docs/plany/gibrid/proverka/krugi111_113.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def bars(times):
    return pd.DataFrame({'timestamp':pd.to_datetime(times,format='mixed'),'open':100.,'high':102.,'low':99.,'close':101.})


def test_conservative_bar_boundary_and_duplicate_rejection():
    raw=bars(['2019-01-03 09:59','2019-01-03 10:00','2019-01-03 18:20','2019-01-03 18:20:01','2019-01-03 18:30'])
    selected=a.clean(raw,'A')
    assert selected.timestamp.tolist()==list(pd.to_datetime(['2019-01-03 10:00','2019-01-03 18:20']))
    with pytest.raises(AssertionError):a.clean(pd.concat([raw,raw.iloc[:1]]),'A')


def test_invalid_selected_ohlc_stops_before_score():
    raw=bars(['2019-01-03 10:00']);raw['low']=103.
    with pytest.raises(AssertionError):a.clean(raw,'A')
    raw=bars(['2019-01-03 10:00']);raw['open']=0.
    with pytest.raises(AssertionError):a.clean(raw,'A')


def test_exact_ranges_and_synchronous_decomposition():
    times=pd.date_range('2019-01-03 10:00',periods=24,freq='10min');parts=[]
    for i in range(12):
        raw=bars(times);raw['close']=100*np.exp(.01+i*.001);parts.append(a.clean(raw,f'T{i}'))
    result=a.aggregate(pd.concat(parts,ignore_index=True));median=.0155
    np.testing.assert_allclose(result[111].iloc[0],24*np.log(102/99)**2/(4*np.log(2)))
    np.testing.assert_allclose(result[112].loc[('T0',pd.Timestamp('2019-01-03'))],24*(.01-median)**2)
    np.testing.assert_allclose(result[113].iloc[0],24*median**2)


def test_market_has_no_personal_24_bar_filter():
    times=pd.date_range('2019-01-03 10:00',periods=24,freq='10min')
    parts=[a.clean(bars(times),f'T{i}') for i in range(12)]+[a.clean(bars(times[:1]),'SPARSE')]
    result=a.aggregate(pd.concat(parts,ignore_index=True))
    assert 'SPARSE' not in result[111].index.get_level_values('ticker')
    assert len(result[113])==1
    insufficient=a.aggregate(pd.concat(parts[:11],ignore_index=True))
    assert insufficient[113].empty


def test_historical_median_excludes_today_and_skips_missing_days():
    J=pd.Series([1.,3.,6.],index=pd.MultiIndex.from_product([['A'],pd.to_datetime(['2019-01-01','2019-01-02','2019-01-04'])],names=['ticker','date']))
    values=a.relative(pd.to_datetime(['2019-01-03','2019-01-04']),['A','A'],J,2)
    assert np.isnan(values[0]);assert values[1]==3.


def test_future_indicator_does_not_change_past_relative():
    J=pd.Series([1.,2.,3.,4.],index=pd.date_range('2019-01-01',periods=4));other=J.copy();other.iloc[-1]=999.
    dates=pd.to_datetime(['2019-01-03']);tickers=['SPARSE']
    np.testing.assert_array_equal(a.relative(dates,tickers,J,2,True),a.relative(dates,tickers,other,2,True))


def test_Z_uses_past_d5_on_full17_grid_not_exported_F(monkeypatch):
    raw=pd.MultiIndex.from_product([a.TICKERS,pd.date_range('2019-01-01',periods=60)],names=['ticker','date']).to_frame(index=False)
    raw['rv']=np.tile(np.arange(1,61,dtype=float),17)
    for col in a.states.NUM[1:]:raw[col]=0.
    monkeypatch.setattr(a.states,'source',lambda end:raw);a.reference.cache_clear()
    own,market=a.reference('full',(pd.Timestamp('2019-03-05'),))
    np.testing.assert_allclose(np.exp(own),58/30.5)
    np.testing.assert_allclose(np.exp(market),58/30.5)
    a.reference.cache_clear()
