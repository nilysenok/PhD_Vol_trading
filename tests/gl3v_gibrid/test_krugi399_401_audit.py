"""Independent publication-version and calendar boundary tests for K402–404."""
from pathlib import Path
import importlib.util
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit399',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi399_401.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def row(**kw):
 values=dict(plan=pd.Timestamp('2019-01-05'),record=pd.Timestamp('2019-01-03'),meeting_form='Очная',повест=1,дивиденд=0,выкуп=0,капитал=1,реорганиз=0);values.update(kw);return SimpleNamespace(**values)

def test_form_exact_unknown():
 assert [a.form(v) for v in ('Очная','Заочная','')]==[0,1,2]
 with pytest.raises(AssertionError):a.form('не указана')
 with pytest.raises(AssertionError):a.form('очная')

def test_calendar_boundaries_no_workday_move():
 for pf in ('2019-01-04','2019-01-05','2019-01-06'):np.testing.assert_array_equal(a.one_message(row(),pd.Timestamp(pf),399),[1,0,0])
 np.testing.assert_array_equal(a.one_message(row(),pd.Timestamp('2019-01-07'),399),[0,0,0])
 for delta in (-1,0,1):
  expected=np.zeros(3);expected[delta+1]=1;np.testing.assert_array_equal(a.one_message(row(),pd.Timestamp('2019-01-03')+pd.Timedelta(days=delta),400),expected)
 np.testing.assert_array_equal(a.one_message(row(record=pd.NaT),pd.Timestamp('2019-01-03'),400),[0,0,0])
 assert a.record_date('03 января 2019 г.')==pd.Timestamp('2019-01-03')
 assert pd.isna(a.record_date(''))

def test_substrings_union_not_count():
 r=row(выкуп=1,капитал=1,реорганиз=1)
 np.testing.assert_array_equal(a.one_message(r,r.plan,401),[1,0,1])

def test_current_id_duplicate_or_future_content():
 t=pd.Timestamp('2019-01-02')
 active=pd.DataFrame([dict(date=t,ticker='SBER',id='1',known=t,plan=pd.Timestamp('2019-01-05'))]*2)
 table=pd.DataFrame([dict(id='1',record=pd.NaT,meeting_form='',повест=0,дивиденд=0,выкуп=0,капитал=0,реорганиз=0),dict(id='2',record=t,meeting_form='Очная',повест=1,дивиденд=1,выкуп=1,капитал=1,реорганиз=1)]).set_index('id')
 np.testing.assert_array_equal(a.signal(active,table,'SBER',t,pd.Timestamp('2019-01-05'),399),[0,0,1])
 before=a.signal(active,table,'SBER',t,pd.Timestamp('2019-01-05'),401)
 table.loc['2','дивиденд']=0
 np.testing.assert_array_equal(before,a.signal(active,table,'SBER',t,pd.Timestamp('2019-01-05'),401))
 active.loc[0,'known']=t+pd.Timedelta(days=1)
 with pytest.raises(AssertionError):a.signal(active,table,'SBER',t,t,399)

def test_strict_maturity_slopes():
 frame=pd.DataFrame(dict(ticker=['A','A','A'],date=pd.to_datetime(['2019-01-01','2019-01-02','2019-01-03']),tp=pd.to_datetime(['2019-01-02','2019-01-03','2019-01-04']),rv=[2.,4.,8.],F=[1.,1.,1.]))
 x=np.ones((3,3));B,b=a.slopes.regression(frame,x,22)
 np.testing.assert_array_equal(b[:2],0.)
 changed=frame.copy();changed.loc[changed.tp.ge('2019-01-03'),'rv']=1000
 np.testing.assert_array_equal(a.slopes.regression(changed,x,22)[1],b)
