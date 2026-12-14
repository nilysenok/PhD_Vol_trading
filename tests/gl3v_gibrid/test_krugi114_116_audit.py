from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec = importlib.util.spec_from_file_location('audit114', Path(__file__).resolve().parents[2] / 'docs/plany/gibrid/proverka/krugi114_116.py')
a = importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    rows = []
    for day in pd.date_range('2020-01-01', periods=3):
        for ticker in range(12):
            rows.append((str(ticker), day, 4. if ticker == 0 else 1., 1.))
    return pd.DataFrame(rows, columns=['ticker', 'tp', 'rv', 'P'])


def test_formulas_and_pseudocount():
    h=sample();q=pd.DataFrame({'ticker':['0','absent'],'date':pd.to_datetime(['2020-01-04']*2)})
    for n in (114,115):
        A=1.25 if n==114 else 1.
        expected=np.sqrt(A)*np.sqrt((8+2*min(4,4/A))/10)
        np.testing.assert_allclose(a.correction(q,h,n,2),[expected,np.sqrt(A)])
    np.testing.assert_allclose(a.correction(q,h,116,2),[np.sqrt(1.25)*np.sqrt(16/10),np.sqrt(1.25)])


def test_strict_maturity_no_future_and_no_old_row_carry():
    h=sample();q=pd.DataFrame({'ticker':['0'],'date':[pd.Timestamp('2020-01-03')]})
    base=a.correction(q,h,114,2)
    h.loc[h.tp.eq(pd.Timestamp('2020-01-03')),'rv']*=1000
    np.testing.assert_array_equal(base,a.correction(q,h,114,2))
    assert a.correction(q,h,114,3)[0]==1.
    # Missing last two observations of asset0; older observation is outside N2.
    h=sample();h=h.loc[~(h.ticker.eq('0')&h.tp.ge(pd.Timestamp('2020-01-02')))]
    # Restore market completeness with another distinct asset, not the missing asset.
    extra=h.loc[h.ticker.eq('1')&h.tp.ge(pd.Timestamp('2020-01-02'))].copy();extra['ticker']='extra'
    h=pd.concat([h,extra],ignore_index=True)
    q['date']=pd.Timestamp('2020-01-04')
    np.testing.assert_allclose(a.correction(q,h,114,2),1.)


def test_market_minimum_and_duplicate_rejection():
    h=sample().loc[lambda p:p.ticker.ne('11')]
    assert a.observations(h,114)[0].empty
    q=pd.DataFrame({'ticker':['0'],'date':[pd.Timestamp('2020-01-04')]})
    np.testing.assert_array_equal(a.correction(q,h,114,2),1.)
    with pytest.raises(AssertionError):a.observations(pd.concat([sample(),sample().iloc[:1]]),114)


def test_clipping_raw_median_and_leave_one_out():
    h=sample().loc[lambda p:p.tp.eq(pd.Timestamp('2020-01-01'))].copy()
    h['rv']=[1e6]+[1.]*11
    market, relative=a.observations(h,116)
    assert market.iloc[0]==1.25
    np.testing.assert_allclose(relative[pd.Timestamp('2020-01-01')]['0'],4.)
    np.testing.assert_allclose(relative[pd.Timestamp('2020-01-01')]['1'],np.exp(-np.log(4)/11))
    market,_=a.observations(h,115)
    assert market.iloc[0]==1.
