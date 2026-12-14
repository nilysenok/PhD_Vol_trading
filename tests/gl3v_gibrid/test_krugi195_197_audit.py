"""Frozen train-only validation, median order, normalization and mature adaptation."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit195',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi195_197.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_both_validation_dates_and_train_not_final_model():
 p=pd.DataFrame({'date':pd.to_datetime(['2015-12-01','2016-01-04','2016-12-01']),'tp':pd.to_datetime(['2016-01-04','2016-02-04','2017-01-04'])})
 assert a.validation_rows(p,2016).index.tolist()==[1]
 part={'chosen':'C','models':{'1':{'sentinel':'wrong'}},'validation':[{'h':1,'spec':'A','train':{'sentinel':'also wrong'}},{'h':1,'spec':'C','train':{'sentinel':'correct'}}]}
 _,selected=a.selected_train(part,1);assert selected['sentinel']=='correct'


def test_median_before_clip_and_count_twelve():
 frame=pd.DataFrame({'ticker':a.UNIVERSE[:12],'tp':pd.Timestamp('2016-06-01')})
 R=np.array([1000.]+[10.]*11)
 np.testing.assert_array_equal(a.ratios(frame,R,True),[8.]+[1.]*11)
 np.testing.assert_array_equal(a.ratios(frame.iloc[:11],R[:11],True),np.full(11,8.))
 np.testing.assert_array_equal(a.ratios(frame,np.full(12,.5),True),np.ones(12))


def test_pooled_mean_is_over_rows_and_q_normalizes_all17_papers():
 frame=pd.DataFrame({'ticker':[a.UNIVERSE[0],a.UNIVERSE[0],a.UNIVERSE[1]],'tp':pd.to_datetime(['2016-01-01','2016-01-02','2016-01-01'])})
 own=a.calibration(frame,[2.,2.,8.],False)
 raw=np.array([256/65,260/64]+[4.]*15)
 np.testing.assert_allclose(own,raw/raw.mean(),rtol=1e-14)
 assert len(own)==17 and abs(own.mean()-1)<5e-16


def test_cold_start_uses_q_and_tp_equal_date_is_unavailable():
 h=pd.DataFrame({'ticker':['A'],'tp':[pd.Timestamp('2020-01-02')],'rv':[2.],'H152_P22':[1.]})
 q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-02','2020-01-03'])})
 prior=pd.Series({'A':.8})
 np.testing.assert_allclose(a.correction(h,q,prior,5),[.8,(2+5*.8)/6])


def test_future_deletion_with_fixed_queries():
 h=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-02','2020-02-02']),'rv':[2.,8.],'H152_P22':[1.,1.]})
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]});prior=pd.Series({'A':1.2})
 changed=h.copy();changed.loc[1,'rv']=1e10
 np.testing.assert_array_equal(a.correction(h,q,prior,5),a.correction(changed,q,prior,5))
 np.testing.assert_array_equal(a.correction(h,q,prior,5),a.correction(h.iloc[:1],q,prior,5))
