from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('deep_independent',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/deep_round_audit.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def frame():
    rows=[]
    for day,number in zip(pd.to_datetime(['2019-12-29','2019-12-30','2019-12-31']),(1,2,6)):
        for j,ticker in enumerate([chr(65+i) for i in range(17)]):
            rows.append(dict(ticker=ticker,date=day,tp=day+pd.Timedelta(days=1),rv=4. if j<number else 1.,state=0,**{a.BASE:1.,'f_harj':2.}))
    rows.append(dict(ticker='A',date=pd.Timestamp('2019-12-28'),tp=pd.Timestamp('2019-12-29'),rv=2.,state=0,**{a.BASE:1.,'f_harj':2.}))
    return pd.DataFrame(rows)


def test_unequal_paper_weights_for_qlike_global_row_weights_for_other_losses():
    p=frame();f=np.full(len(p),2.);v,axes,l0,e0,e,_=a.contributions(p,f)
    ratio=p.rv/p[a.BASE];ell=ratio-np.log(ratio)-1
    np.testing.assert_allclose(l0.sum(),ell.groupby(p.ticker).mean().mean())
    assert not np.isclose(l0.sum(),ell.mean())
    np.testing.assert_allclose(v[:,2].sum(),np.mean((p.rv-f)**2)-np.mean((p.rv-p[a.BASE])**2))
    np.testing.assert_allclose(v[:,3].sum(),np.mean(abs(p.rv-f))-np.mean(abs(p.rv-p[a.BASE])))


def test_baseline_shock_partition_and_exact_fourfold_crossings_origin_month():
    p=frame();f=p[a.BASE].to_numpy().copy();f[0]=2.;f[1]=.25
    v,axes,*_=a.contributions(p,f)
    assert v[:,6].sum()==1 and v[:,7].sum()==1
    assert {k:int((axes['shock']==k).sum()) for k in ('single','few','many','rest')}=={'single':1,'few':2,'many':6,'rest':43}
    assert axes['shock'][1]=='rest' and v[1,7]==1
    assert axes['direction'][:3].tolist()==['up','down','same']
    assert set(axes['year'])=={'2019'} and set(axes['month'])=={'2019-12'}
    assert pd.Timestamp('2020-01-01') in p.tp.tolist()
    groups=a.grouped(v,axes)
    for axis in axes:
        same=[r for r in groups if r['axis']==axis]
        np.testing.assert_allclose([sum(r[k] for r in same) for k in a.VALUES],v.sum(axis=0))
    np.testing.assert_allclose(v[:,5].sum()-v[:,4].sum(),v[:,1].sum())


def test_joint_bounds_intersection_and_daily_correlation():
    p=pd.DataFrame({'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-03','2020-01-03'])})
    change=np.array([[-1.,0.,1.],[-2.,-3.,-1.],[0.,-4.,-2.],[1.,2.,3.]])
    r=a.joint(p,np.full(4,10.),change)
    assert r['any_win']==3 and r['all_win']==1 and r['ceiling']==30. and r['oracle']==8.
    expected=np.corrcoef(np.array([[-1.,0.,1.],[-2.,-3.,-1.],[1.,-2.,1.]]).T)
    np.testing.assert_allclose([r['c12'],r['c13'],r['c23']],[expected[0,1],expected[0,2],expected[1,2]])


def test_no_changes_gives_no_improvements_and_undefined_correlations():
    p=frame();v,_,*_=a.contributions(p,p[a.BASE])
    np.testing.assert_array_equal(v[:,1:8],0.)
    r=a.joint(p,np.ones(len(p)),np.zeros((len(p),3)))
    assert r['any_win']==r['all_win']==0 and r['ceiling']==r['oracle']==0.
    assert np.isnan([r['c12'],r['c13'],r['c23']]).all()


def test_invalid_scale_and_duplicate_forecast_key_rejected():
    p=frame();f=p[a.BASE].to_numpy().copy();f[0]=0.
    with pytest.raises(AssertionError):a.contributions(p,f)
    duplicate=pd.concat([p,p.iloc[:1]],ignore_index=True)
    with pytest.raises(AssertionError):a.contributions(duplicate,duplicate[a.BASE])
