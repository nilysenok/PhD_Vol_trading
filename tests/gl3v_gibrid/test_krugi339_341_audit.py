from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit339',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi339_341.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def raw(count=30):
    return pd.DataFrame([dict(date=day,ticker=t,rv=float(i+1)*(j+1),jump=float(i+1)*(j+1)*((j%5)/10)) for i,day in enumerate(pd.date_range('2014-01-01',periods=count)) for j,t in enumerate(a.UNIVERSE)])


def test_equal_shares_zero_concentration_and_single_paper_redistribution():
    q=pd.DataFrame(np.zeros((1,17)),columns=a.UNIVERSE,index=pd.to_datetime(['2020-01-01']))
    D,L,product=a.vector(q);np.testing.assert_array_equal(D,0.);np.testing.assert_array_equal(L,0.);np.testing.assert_array_equal(product,0.)
    q.iloc[0,0]=16.;D,L,product=a.vector(q)
    share=np.r_[17/33,np.repeat(1/33,16)];local=np.log(17*share);expected=np.sum(share*local)/np.log(17)
    np.testing.assert_allclose(D.iloc[0],expected);np.testing.assert_allclose(L.iloc[0],local);np.testing.assert_allclose(product.iloc[0],expected*local)
    assert 0<expected<1


def test_positive_complete_dates_warmup_and_past_V_without_252_centering():
    p=raw();parts=a.transform(p,339)
    assert len(parts[0])==8 and parts[0].index.min()==pd.Timestamp('2014-01-23')
    #At session23 V is median1..22 times each paper scale; ratio cancels scale.
    relative=pd.DataFrame([[23*(1-j%5/10)/11.5 for j in range(17)]],index=[pd.Timestamp('2014-01-23')],columns=a.UNIVERSE)
    for actual,expected in zip(parts,a.vector(relative)):np.testing.assert_allclose(actual.iloc[:1],expected)
    bad=p.copy();bad.loc[0,'jump']=bad.loc[0,'rv']+1
    assert len(a.transform(bad,339)[0])==7
    with pytest.raises(AssertionError):a.transform(pd.concat([p,p.iloc[:1]]),339)


def test_rv_unit_invariance_including_individual_paper_scales():
    p=raw();scale={t:2.**j for j,t in enumerate(a.UNIVERSE)};changed=p.copy()
    factor=changed.ticker.map(scale).to_numpy()*10000
    changed['rv']*=factor;changed['jump']*=factor
    for n in (339,340,341):
        for x,y in zip(a.transform(p,n),a.transform(changed,n)):np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-14)


def test_migration_is_difference_of_daily_vectors_before_smoothing():
    p=raw();normal=a.transform(p,339);jump=a.transform(p,340);migration=a.transform(p,341)
    for c,n,j in zip(migration,normal,jump):np.testing.assert_array_equal(c,j-n)
    assert np.any(abs(migration[2].to_numpy())>0)
    assert not np.allclose(migration[2],migration[0]*migration[1])


def test_h_window_strict_asof_incomplete_history_and_clip_after_mean():
    index=pd.date_range('2020-01-01',periods=2)
    parts=(pd.DataFrame({'A':[.1,.1]},index=index),pd.DataFrame({'A':[-100.,1.]},index=index),pd.DataFrame({'A':[-10.,.1]},index=index))
    q=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-03'])})
    x,date=a.features(q,parts,2)
    np.testing.assert_array_equal(x[:2],0.);np.testing.assert_allclose(x[2],[.1,-2.,-2.])
    assert np.isnat(date[0]) and date[1]==np.datetime64('2020-01-01')
    q['tp']=pd.Timestamp('2099-01-01');np.testing.assert_array_equal(a.features(q,parts,2)[0],x)


def test_future_values_or_completeness_do_not_change_past_features():
    p=raw();cut=pd.Timestamp('2014-01-28');changed=p.copy();changed.loc[changed.date.ge(cut),['rv','jump']]=np.nan
    q=pd.DataFrame({'ticker':[a.UNIVERSE[0]]*3,'date':pd.to_datetime(['2014-01-26','2014-01-27','2014-01-28'])})
    for n in (339,340,341):
        first=a.transform(p,n);second=a.transform(changed,n)
        for h in (1,5,22):
            x,date=a.features(q,first,h);y,date2=a.features(q,second,h)
            np.testing.assert_array_equal(x,y);pd.testing.assert_index_equal(pd.DatetimeIndex(date),pd.DatetimeIndex(date2))
