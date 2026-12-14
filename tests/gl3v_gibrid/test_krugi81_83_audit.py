import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit81',Path('docs/plany/gibrid/proverka/krugi81_83.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_february_2022_holiday_gap():
    p=a.project(pd.Series(pd.to_datetime(['2022-02-22','2022-02-23','2022-02-24'])),1)
    assert p.Q.tolist()==list(pd.to_datetime(['2022-02-24','2022-02-24','2022-02-25']))
    assert p.L.tolist()==[2,2,1] and p.U.tolist()==[1,1,0]


def test_weekend_has_gap_but_no_holiday_weekday():
    p=a.project(pd.Series(pd.to_datetime(['2024-02-09'])),1)
    assert p.Q.iloc[0]==pd.Timestamp('2024-02-12') and p.L.iloc[0]==3 and p.U.iloc[0]==0


def test_january_only_fixed_holidays_no_transfers():
    p=a.project(pd.Series(pd.to_datetime(['2023-12-29'])),1)
    assert p.Q.iloc[0]==pd.Timestamp('2024-01-09') and p.U.iloc[0]==6 and p.L.iloc[0]==11


def test_current_and_future_raw_state_are_excluded():
    raw=pd.MultiIndex.from_product([[f'T{i}' for i in range(17)],pd.date_range('2014-01-01',periods=90)],names=['ticker','date']).to_frame(index=False)
    raw['rv']=.001
    for col in a.states.NUM[1:]:raw[col]=.0002
    keys=raw.loc[raw.date.eq('2014-03-01'),['ticker','date']]
    first=a.states.design(raw,keys);raw.loc[raw.date.ge('2014-03-01'),a.states.NUM]*=1000
    pd.testing.assert_frame_equal(first,a.states.design(raw,keys),check_exact=True)


def test_weekend_origins_zero_correction():
    events,prices=a.inputs();events=events.iloc[:0]
    dates=pd.to_datetime(['2019-02-23','2019-02-24'])
    p=pd.DataFrame({'ticker':'SBER','date':dates,'tp':dates,'rv':.001,'A':.001,'B':.001,'f_harj':.001,'period_tag':'T2019'})
    for n in (81,82,83):
        for rule,value in a.forecasts(p,1,n,events,prices).items():
            np.testing.assert_array_equal(value.X,0.)
            np.testing.assert_array_equal(value[f'H{n}_{rule}'],value.baseline_reference)
