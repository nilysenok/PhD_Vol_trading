from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit207',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi207_209.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def bars(returns,count=24):
    r=np.resize(returns,count)
    return pd.DataFrame({'timestamp':pd.date_range('2020-01-01 10:00',periods=count,freq='10min'),
      'open':10.,'close':10*np.exp(r),'high':np.arange(count)+20.,'low':5.,'volume':np.arange(count)+1.})


def test_exact_daily_formulas_second_candle_reversal_and_order():
    b=bars([.01,-.02,0.,.03]);g=a.daily(b.sample(frac=1,random_state=1),'A').iloc[0]
    r=np.log(b.close/b.open).to_numpy();u=(b.close*b.volume).to_numpy();v=np.log(b.high/b.low).to_numpy()
    np.testing.assert_allclose(g[207],np.sum(v[u<np.median(u)]**2)/np.sum(v*v))
    np.testing.assert_allclose(g[208],np.sum(u*np.minimum(abs(r)/v,1))/u.sum())
    reverse=((r[1:]>0)&(r[:-1]<0))|((r[1:]<0)&(r[:-1]>0))
    np.testing.assert_allclose(g[209],np.sum(v[1:][reverse]**2)/np.sum(v*v))
    assert not np.isclose(g[209],np.sum(v[:-1][reverse]**2)/np.sum(v*v))
    assert a.daily(b.iloc[:23],'A').empty


def test_strict_low_turnover_median_and_zero_range_guards():
    b=bars([0.]);b['close']=10.;b['volume']=1.
    assert a.daily(b,'A')[207].iloc[0]==0.
    b['high']=10.;b['low']=10.
    np.testing.assert_array_equal(a.daily(b,'A').iloc[0].to_numpy(),[0.,0.,0.])
    b['volume']=0.
    assert a.daily(b,'A').empty


def test_efficiency_upper_bound_and_lagged_prefix():
    b=bars([.01]);b['high']=10.001;b['low']=10.
    np.testing.assert_allclose(a.daily(b,'A')[208].iloc[0],1.)
    series=pd.DataFrame({207:np.arange(30.)/30,208:.5,209:0.},index=pd.date_range('2020-01-01',periods=30))
    rows=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-03'])})
    x=a.lagged_features(rows,{'A':series},207)
    np.testing.assert_array_equal(x[0],[0.,0.,0.]);np.testing.assert_allclose(x[1],[1/30-.5/30,0.,0.])
    changed=series.copy();changed.loc[changed.index>=pd.Timestamp('2020-01-03'),207]=1e6
    np.testing.assert_array_equal(x,a.lagged_features(rows,{'A':changed},207))


def test_only_nondividend_part_scaled():
    p=pd.DataFrame({'C':[2.],'M':[3.],'w':[.25],'K':[4.],'L':[2.],'D':[7.]})
    base=a.old.apply(p,np.array([0.]));new=a.old.apply(p,np.array([np.log(2)]))
    np.testing.assert_allclose(new-(p.C*p.D),2*(base-(p.C*p.D)))
