from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit156',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi156_158.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A']*5+['B']*5,
        'date':list(pd.date_range('2020-01-01',periods=5))*2,
        'tp':list(pd.date_range('2020-01-03',periods=5))*2,
        'L':[1.,2.,4.,8.,16.]*2,'K':[1.,1.,2.,2.,4.]*2,
        'F':[1.]*10,'rv':[2.]*10})


def test_level_strict_maturity_and_paper_separation():
    p=sample();z=a.relative_levels(p,'L')
    np.testing.assert_allclose(z[:4],[0.,0.,0.,2.])
    changed=p.copy();changed.loc[changed.ticker.eq('B'),'L']*=1e6
    np.testing.assert_array_equal(z[:5],a.relative_levels(changed,'L')[:5])
    #AtJan3 targetJan3 is not mature; atJan4 onlyJan1-origin is available.
    assert z[2]==0 and z[3]==2.


def test_last_63_not_entire_paper_history():
    dates=pd.date_range('2020-01-01',periods=70)
    p=pd.DataFrame({'ticker':'A','date':dates,'tp':dates+pd.Timedelta(days=1), 'L':np.exp(np.arange(70)*.01)})
    z=a.relative_levels(p,'L');expected=np.log(p.L.iloc[-1])-np.log(p.L.iloc[5:68]).mean()
    np.testing.assert_allclose(z[-1],expected)


def test_exact_global_and_paper_slopes_and_sign_design():
    p=sample().iloc[:2].copy();p['tp']=pd.to_datetime(['2020-01-02','2020-01-05']);p['date']=pd.to_datetime(['2020-01-01','2020-01-03'])
    x=np.ones((2,1));expected=(1+5/18)/6
    np.testing.assert_allclose(a.correction(p,x,5),[0.,expected])
    np.testing.assert_array_equal(a.design([-1,1],[0,0],157),[[-1,0],[0,1]])
    np.testing.assert_array_equal(a.design([-2,2],[2,-2],158),[[-2],[2]])


def test_future_targets_and_inputs_do_not_change_past():
    p=sample();cut=pd.Timestamp('2020-01-04');past=p.date.le(cut)
    changed=p.copy();changed.loc[changed.tp.ge(cut),'rv']*=1e6
    #Future forecast inputs only: current L/K remain legitimately known.
    changed.loc[changed.date.gt(cut),['L','K','F']]*=1000
    for n in (156,157,158):
        x=a.design(a.relative_levels(p,'L'),a.relative_levels(p,'K'),n)
        xx=a.design(a.relative_levels(changed,'L'),a.relative_levels(changed,'K'),n)
        for k in (5,22,63):
            #Compare date=cut: earlier rows may have legitimately known outcomes changed.
            q=p.date.eq(cut)
            np.testing.assert_allclose(a.correction(p,x,k)[q],a.correction(changed,xx,k)[q],rtol=0,atol=0)


def test_final_log_cap_and_zero_signal():
    p=sample();p['rv']=1e10
    x=np.ones((len(p),1))*2
    value=a.correction(p,x,.001)
    assert np.max(value)<=np.log(2) and np.min(value)>=-np.log(2)
    np.testing.assert_array_equal(a.correction(p,np.zeros_like(x),5),np.zeros(len(p)))
