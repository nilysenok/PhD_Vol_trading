import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit180',Path('docs/plany/gibrid/proverka/krugi180_182.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
UNIVERSE=tuple(chr(65+i) for i in range(17))


def messages():
    return pd.DataFrame({'ticker':['A','A','A','B','B','C'],'kind':[0,0,1,0,0,0],'known':pd.to_datetime(['2020-06-11','2019-06-18','2018-06-11','2020-06-11','2019-06-11','2018-06-11'])})


def test_yearly_max_mean_and_all_sixteen_peers_with_zeros():
    q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2021-06-10'])});x=a.features(q,messages(),1,UNIVERSE)
    np.testing.assert_allclose(x[180],[[1.,1.,0.]])
    np.testing.assert_allclose(x[181],[[(1+np.exp(-1))/3,1/3,0.]])
    np.testing.assert_allclose(x[182],[[1.,np.exp(-1)/2,3/48]])


def test_missing_years_keep_divisor_three_and_messages_are_not_summed():
    d=messages().iloc[:1];d=pd.concat([d,d.assign(known=pd.Timestamp('2020-06-12'))]);q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2021-06-10'])})
    x=a.features(q,d,1,UNIVERSE);assert x[180][0,0]==1.;np.testing.assert_allclose(x[181][0,0],1/3)


def test_calendar_is_weekdays_and_leap_day_rolls_to_feb28():
    assert a.projected(pd.Timestamp('2024-03-02'),5)==pd.Timestamp('2024-03-08')
    target=a.projected(pd.Timestamp('2024-02-28'),1)
    assert target==pd.Timestamp('2024-02-29');assert a.anniversary(target,1)==pd.Timestamp('2023-02-28')


def test_31_days_included_32_excluded_and_known_today_excluded():
    center=pd.DatetimeIndex(['2020-06-11']);query=pd.DatetimeIndex(['2021-06-10'])
    np.testing.assert_allclose(a.peaks(pd.to_datetime(['2020-07-12']),center,query),np.exp(-31/7))
    np.testing.assert_array_equal(a.peaks(pd.to_datetime(['2020-07-13']),center,query),0.)
    np.testing.assert_array_equal(a.peaks(center,center,center),0.)


def test_future_messages_and_actual_tp_do_not_enter_features():
    q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2021-06-10']),'tp':pd.to_datetime(['2021-06-11'])});d=messages()
    future=pd.DataFrame({'ticker':['A'],'kind':[0],'known':pd.to_datetime(['2021-06-11'])})
    first=a.features(q,d,1,UNIVERSE);q['tp']=pd.Timestamp('2030-01-01');second=a.features(q,pd.concat([d,future]),1,UNIVERSE)
    for n in (180,181,182):np.testing.assert_array_equal(first[n],second[n])


def test_future_target_facts_do_not_change_market_or_paper_ridge():
    p=pd.MultiIndex.from_product([['A','B'],pd.date_range('2019-01-01',periods=8)],names=['ticker','date']).to_frame(index=False)
    p['tp']=p.date+pd.Timedelta(days=2);p['F']=1.;p['rv']=np.linspace(1.,2.,len(p));x=np.random.default_rng(42).uniform(size=(len(p),3));other=p.copy();cut=pd.Timestamp('2019-01-06');other.loc[other.tp.ge(cut),'rv']=99.
    for k in (5,22,63):
        first,b=a.old.old.regression(p,x,k);changed,b2=a.old.old.regression(other,x,k);mask=p.date.le(cut)
        np.testing.assert_array_equal(first[mask],changed[mask]);np.testing.assert_array_equal(b[mask],b2[mask])
