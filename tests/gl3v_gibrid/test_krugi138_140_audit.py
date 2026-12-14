from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit138',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi138_140.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
        'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),
        'K':[1.,1.,1.],'L':[2.,2.,.5],'M':[1.,1.,1.],'D':[1.,1.,1.],'rv':[6.,24.,100.]})


def test_tp_equal_and_future_outcomes_are_excluded():
    history=sample();query=history.iloc[[0]].copy();query['date']=pd.Timestamp('2020-01-04')
    altered=history.copy();altered.loc[altered.tp.ge(query.date.iloc[0]),'rv']*=1e6
    for n in (138,139,140):
        for ridge in (1,10,100):
            np.testing.assert_array_equal(a.response(history,query,n,ridge),a.response(altered,query,n,ridge))
    query['date']=pd.Timestamp('2020-01-03')
    np.testing.assert_array_equal(a.response(history,query,138,1),[0.])


def test_exact_one_step_sum_not_average_and_coefficient_clip():
    history=sample().iloc[[0]].copy();query=history.copy();query['date']=pd.Timestamp('2020-01-04')
    x=np.log(2.);expected=x*x/(2*x*x+1)
    np.testing.assert_allclose(a.response(history,query,138,1),[expected])
    history=pd.concat([history,history.assign(ticker='B')],ignore_index=True)
    np.testing.assert_allclose(a.response(history,query,138,1),[2*x*x/(4*x*x+1)])
    history['rv']=1e10
    np.testing.assert_allclose(a.response(history,query,138,1e-8),[x])


def test_separate_assets_and_empty_history():
    history=sample();query=history.iloc[[0]].copy();query['date']=pd.Timestamp('2020-01-06')
    altered=history.copy();altered.loc[altered.ticker.eq('B'),'rv']=1e-6
    np.testing.assert_array_equal(a.response(history,query,140,1),a.response(altered,query,140,1))
    query['ticker']='absent'
    np.testing.assert_array_equal(a.response(history,query,140,1),[0.])


def test_features_order_and_sign_splits():
    K=np.array([1.,1.]);L=np.array([.5,2.])
    x=a.features(K,L,139)
    np.testing.assert_allclose(x,[[-np.log(2),0],[0,np.log(2)]])
