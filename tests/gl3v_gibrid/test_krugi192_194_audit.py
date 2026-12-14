from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit192',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi192_194.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def bars(returns,count=24):
    r=np.resize(returns,count)
    return pd.DataFrame({'timestamp':pd.date_range('2020-01-01 10:00',periods=count,freq='10min'),
      'open':10.,'close':10*np.exp(r),'high':20.,'low':5.,'volume':1.})


def test_exact_daily_measures_zero_pairs_and_order():
    b=bars([.01,-.01,0.])
    result=a.daily(b.sample(frac=1,random_state=1),'A').iloc[0]
    r=np.log(b.close/b.open).to_numpy();expected=(((r[1:]>0)&(r[:-1]<0))|((r[1:]<0)&(r[:-1]>0))).sum()/23
    np.testing.assert_allclose(result[192],expected)
    u=b.close*b.volume;np.testing.assert_allclose(result[193],np.sum((u/u.sum())**2))
    np.testing.assert_allclose(result[194],8/24)
    assert a.daily(b.iloc[:23],'A').empty


def test_zero_indicators_retained_positive_turnover_required():
    result=a.daily(bars([.01]),'A')
    assert len(result)==1 and result[192].iloc[0]==0 and result[194].iloc[0]==0
    b=bars([0.]);b['volume']=0.
    assert a.daily(b,'A').empty
    b=bars([0.]);assert a.daily(b,'A')[194].iloc[0]==1.


def test_strict_lag_and_incomplete_windows():
    series=pd.DataFrame({192:np.arange(30.)/30,193:.5,194:0.},index=pd.date_range('2020-01-01',periods=30))
    rows=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-03'])})
    x=a.lagged_features(rows,{'A':series},192)
    np.testing.assert_array_equal(x[0],[0.,0.,0.])
    np.testing.assert_allclose(x[1],[4*(1/30-.5/30),0.,0.])
    mutated=series.copy();mutated.loc[mutated.index>=pd.Timestamp('2020-01-03'),192]=1e6
    np.testing.assert_array_equal(x,a.lagged_features(rows,{'A':mutated},192))


def test_only_nondividend_part_scaled():
    p=pd.DataFrame({'C':[2.],'M':[3.],'w':[.25],'K':[4.],'L':[2.],'D':[7.]})
    zero=a.apply(p,np.array([0.]));up=a.apply(p,np.array([np.log(2)]))
    np.testing.assert_allclose(zero,[29.]);np.testing.assert_allclose(up,[44.])
    dividend=(p.C*p.D).to_numpy()
    np.testing.assert_allclose(up-dividend,2*(zero-dividend))
