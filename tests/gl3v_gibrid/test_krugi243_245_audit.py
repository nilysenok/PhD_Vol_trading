from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit243',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi243_245.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_zero_sign_resets_both_paper_and_market_runs():
    dates=pd.date_range('2020-01-01',periods=5)
    calendar=pd.DataFrame(np.ones((5,17)),index=dates,columns=range(17))
    calendar.iloc[2]=0.;calendar.iloc[3:]=-1.
    P,N,MP,MN=a.runs(calendar)
    np.testing.assert_array_equal(P[:,0],[1,2,0,0,0]);np.testing.assert_array_equal(N[:,0],[0,0,0,1,2])
    np.testing.assert_array_equal(MP,[1,2,0,0,0]);np.testing.assert_array_equal(MN,[0,0,0,1,2])
    query=pd.DataFrame({'ticker':[0],'date':[dates[-1]+pd.Timedelta(days=1)]})
    np.testing.assert_allclose(a.signals(calendar,query,244),[[2/5,2/22,2/63]])
    np.testing.assert_array_equal(a.signals(calendar,query,245),np.zeros((1,3)))


def test_market_is_sign_sum_and_zero_market_with_odd_population():
    calendar=pd.DataFrame([[-1.]*16+[1.],[-1.]*8+[1.]*8+[0.]],index=pd.date_range('2020-01-01',periods=2))
    P,N,MP,MN=a.runs(calendar)
    np.testing.assert_array_equal(MN,[1,0]);np.testing.assert_array_equal(MP,[0,0])
    query=pd.DataFrame({'ticker':[16],'date':[pd.Timestamp('2020-01-02')]})
    np.testing.assert_allclose(a.signals(calendar,query,245),[[2/5,2/22,2/63]])


def test_full_dates_only_calendar_gaps_do_not_reset_runs():
    index=pd.MultiIndex.from_product([list(range(17)),pd.to_datetime(['2020-01-01','2020-01-02','2020-01-10'])],names=['ticker','tp'])
    frame=index.to_frame(index=False).assign(F=1.,rv=2.)
    frame.loc[frame.tp.eq('2020-01-02'),'rv']=1.
    frame=frame.drop(frame.loc[frame.tp.eq('2020-01-02')&frame.ticker.eq(16)].index)
    calendar=a.sign_calendar(frame);assert len(calendar)==2
    query=pd.DataFrame({'ticker':[0],'date':[pd.Timestamp('2020-01-11')]})
    np.testing.assert_allclose(a.signals(calendar,query,243),[[2/5,2/22,2/63]])


def test_strict_maturity_current_zero_and_future_signs_excluded():
    calendar=pd.DataFrame(np.ones((10,17)),index=pd.date_range('2020-01-01',periods=10))
    query=pd.DataFrame({'ticker':[0,0],'date':pd.to_datetime(['2020-01-01','2020-01-04'])})
    changed=calendar.copy();changed.loc[changed.index>=pd.Timestamp('2020-01-04')]=-1.
    for n in (243,244,245):np.testing.assert_array_equal(a.signals(calendar,query,n),a.signals(changed,query,n))
    np.testing.assert_array_equal(a.signals(calendar,query,243)[0],np.zeros(3))
    np.testing.assert_allclose(a.signals(calendar,query,243)[1],[3/5,3/22,3/63])
