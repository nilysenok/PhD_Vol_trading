from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit225',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi225_227.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    index=pd.MultiIndex.from_product([list(range(17)),pd.date_range('2020-01-01',periods=8)],names=['ticker','tp'])
    p=index.to_frame(index=False).assign(F=1.,rv=1.)
    p.loc[p.ticker.eq(0),'rv']=4.
    return p


def test_exact_three_relative_definitions_and_full_dates_only():
    p=sample();p=p.drop(p.loc[p.ticker.eq(16)&p.tp.eq('2020-01-08')].index)
    for source in (222,223,224):
        calendar=a.relative_calendar(p,source)
        assert len(calendar)==7
        if source==222:np.testing.assert_allclose(calendar.iloc[0,0],17*4/20)
        elif source==223:np.testing.assert_allclose(calendar.iloc[0,0],2*17/18)
        else:np.testing.assert_allclose(calendar.iloc[0,0],4.)
    equal=sample();equal['rv']=1.
    for source in (222,223,224):np.testing.assert_array_equal(a.relative_calendar(equal,source),np.ones((8,17)))


def test_strict_maturity_prefix_formula_and_full_population_centering():
    calendar=a.relative_calendar(sample(),222)
    query=pd.DataFrame({'ticker':[0,0],'date':pd.to_datetime(['2020-01-01','2020-01-04'])})
    actual=a.signals(calendar,query,5)
    assert actual[0]==0.
    r=calendar.to_numpy();v=(22+r[:3].sum(axis=0))/(22+3)
    expected=np.log(v)-np.log(v).mean()
    np.testing.assert_allclose(actual[1],expected[0])
    allpapers=pd.DataFrame({'ticker':list(range(17)),'date':pd.Timestamp('2020-01-04')})
    full=a.signals(calendar,allpapers,5)
    np.testing.assert_allclose(full.mean(),0.,atol=1e-15)
    np.testing.assert_array_equal(actual[1:2],full[:1])


def test_unrequested_h1_date_and_recent_memory():
    calendar=a.relative_calendar(sample(),224)
    query=pd.DataFrame({'ticker':[0],'date':[pd.Timestamp('2020-01-20')]})
    #No h1 request/target at20Jan; still evaluate all known dates directly.
    value=a.signals(calendar,query,5)
    v=(22+calendar.iloc[-5:].to_numpy().sum(axis=0))/27
    np.testing.assert_allclose(value,[np.log(v[0])-np.log(v).mean()])


def test_future_and_simultaneous_target_facts_do_not_change_today():
    p=sample();query=pd.DataFrame({'ticker':[0,1],'date':pd.Timestamp('2020-01-04')})
    changed=p.copy();changed.loc[changed.tp.ge('2020-01-04')&changed.ticker.eq(0),'rv']*=1e6
    for source in (222,223,224):
        for m in (5,22,63):
            np.testing.assert_array_equal(a.signals(a.relative_calendar(p,source),query,m),a.signals(a.relative_calendar(changed,source),query,m))
