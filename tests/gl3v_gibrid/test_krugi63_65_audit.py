import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit63',Path('docs/plany/gibrid/proverka/krugi63_65.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_explicit_confirmations_fixed_cohort():
    events,_=a.inputs()
    assert len(events)==80 and events.agm_known.notna().sum()==60
    assert events.loc[events.status.ne('утверждена'),'agm_known'].isna().all()


def test_uncompleted_delay_does_not_enter_history():
    dates=pd.Series(pd.to_datetime(['2020-03-03','2020-03-04','2020-03-10']))
    old=pd.to_datetime(['2020-03-02','2020-03-03'])
    extended=old.append(pd.DatetimeIndex(['2020-03-09']))
    np.testing.assert_array_equal(a.delays(dates.iloc[:2],20,old),a.delays(dates.iloc[:2],20,extended))
    assert a.delays(dates.iloc[2:],20,extended)[0,1:].sum()>0


def test_no_calendar_future():
    dates=pd.Series(pd.to_datetime(['2025-03-03','2025-03-04']))
    history=pd.date_range('2025-02-01','2025-03-02')
    for mode in ('BUS','RHYTHM','HOLIDAY'):
        p=pd.DataFrame({'date':dates})
        q,e=a.projected(p,5,pd.Timestamp('2025-03-10'),mode,history)
        q2,e2=a.projected(p,5,pd.Timestamp('2025-03-10'),mode,history.append(pd.DatetimeIndex(['2025-03-08','2025-03-09'])))
        np.testing.assert_array_equal(q,q2);np.testing.assert_array_equal(e,e2)


def test_future_status_and_confirmation_do_not_change_forecast():
    events,prices=a.inputs();events=events.head(1).copy()
    dates=pd.bdate_range('2018-01-02',periods=270)
    t=events.ticker.iloc[0]
    p=pd.DataFrame({'ticker':t,'date':dates,'tp':dates,'rv':.001,'A':.001,'B':.001,'f_harj':.001,'period_tag':'full'})
    ev=events.copy();ev['known']=pd.Timestamp('2018-01-01');ev['record']=pd.Timestamp('2018-06-22');ev['stop']=pd.Timestamp('2019-01-01');ev['agm_known']=pd.Timestamp('2019-01-01')
    price=pd.DataFrame({'ticker':t,'date':pd.date_range('2017-12-30','2019-12-31'),'close':ev.dps.iloc[0]*20})
    mask=p.date.lt('2019-01-01')
    changed=ev.copy();changed['status']='otkloneno';changed['agm_known']=pd.Timestamp('2200-01-01')
    for n in (63,64,65):
        first=a.forecast(p,5,n,ev,price,dates);second=a.forecast(p,5,n,changed,price,dates)
        for rule in a.RULES[n]:
            np.testing.assert_array_equal(first.loc[mask,f'H{n}_{rule}'],second.loc[mask,f'H{n}_{rule}'])
            shifted=first[f'add_{rule}'].groupby(first.ticker).shift(250).fillna(0)
            np.testing.assert_array_equal(first[f'H{n}_{rule}_k'],first.baseline+shifted)
