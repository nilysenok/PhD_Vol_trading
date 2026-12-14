from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit204',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi204_206.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def bars(returns,count=24):
    r=np.resize(returns,count)
    return pd.DataFrame({'timestamp':pd.date_range('2020-01-01 10:00',periods=count,freq='10min'),
      'open':10.,'close':10*np.exp(r),'high':20.,'low':5.,'volume':np.arange(count)+1.})


def test_exact_daily_signed_weighted_and_extreme_factors():
    b=bars([.01,-.02,0.,.03]);g=a.daily(b.sample(frac=1,random_state=1),'A').iloc[0]
    r=np.log(b.close/b.open).to_numpy();v=(b.close*b.volume).to_numpy()
    np.testing.assert_allclose(g[204],np.sum(v*np.sign(r))/v.sum())
    np.testing.assert_allclose(g[205],np.sum(v*r)/np.sqrt(v.sum()*np.sum(v*r*r)))
    chosen=(abs(r)>=np.quantile(abs(r),.9,method='linear'))&(r!=0)
    np.testing.assert_allclose(g[206],v[chosen].sum()/v.sum())
    assert a.daily(b.iloc[:23],'A').empty


def test_zero_denominator_nonzero_filter_and_inclusive_quantile_ties():
    g=a.daily(bars([0.]),'A').iloc[0]
    np.testing.assert_array_equal(g.to_numpy(),[0.,0.,0.])
    g=a.daily(bars([.01]),'A').iloc[0]
    np.testing.assert_allclose(g.to_numpy(),[1.,1.,1.])
    empty=bars([.01]);empty['volume']=0.
    assert a.daily(empty,'A').empty


def test_multiplier_one_incomplete_history_and_strict_lag():
    series=pd.DataFrame({204:np.arange(30.)/30,205:.5,206:0.},index=pd.date_range('2020-01-01',periods=30))
    rows=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-03'])})
    x=a.lagged_features(rows,{'A':series},204)
    np.testing.assert_array_equal(x[0],[0.,0.,0.])
    np.testing.assert_allclose(x[1],[1/30-.5/30,0.,0.])
    mutated=series.copy();mutated.loc[mutated.index>=pd.Timestamp('2020-01-03'),204]=1e6
    np.testing.assert_array_equal(x,a.lagged_features(rows,{'A':mutated},204))


def test_calendar_dividend_part_unchanged():
    p=pd.DataFrame({'C':[2.],'M':[3.],'w':[.25],'K':[4.],'L':[2.],'D':[7.]})
    before=a.old.apply(p,np.array([0.]));after=a.old.apply(p,np.array([np.log(2)]))
    dividend=(p.C*p.D).to_numpy()
    np.testing.assert_allclose(after-dividend,2*(before-dividend))
