from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit306',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi306_308.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def history():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-01']),
                         'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-03']),
                         'rv':[2.,.5,2.],a.BASE:[1.,1.,1.],'state':[0,0,0]})


def test_contrast_uses_current_state_reference_and_personal_count_not_market_count():
    h=history();groups=np.array([0,8,16]);q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-05','2020-01-05']),'state':[0,0]})
    u,r,B=a.contrast(h,groups,q,np.array([0,16]),5)
    np.testing.assert_allclose(u,[(1+5/18)/6,1/18])
    np.testing.assert_allclose(r,[(.5+5*1.5/20)/7]*2)
    assert B[0]>0 and B[1]==0
    assert a.counts(h,groups,q,np.array([0,16])).tolist()==[1,0]


def test_cold_state_always_neutral_even_with_own_mature_cold_errors():
    h=history();q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-05')],'state':[0]})
    u,r,B=a.contrast(h,np.array([32,8,32]),q,np.array([32]),5)
    assert u[0]!=r[0] and u[0]!=0
    assert B.tolist()==[0.]


def test_log_contrast_before_final_clip_and_missing_transition_override():
    B=a.bounded_contrast(np.array([7.,-.875,1.,1.]),np.array([1.,-.75,.5,.5]),np.array([0,0,32,0]),np.array([1,1,1,0]))
    np.testing.assert_allclose(B,[np.log(2),-np.log(2),0,0])


def test_future_targets_do_not_change_either_estimate_or_personal_count():
    h=history();q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-03','2020-01-04']),'state':[0,0]});g=np.array([0,8,0])
    changed=h.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']=1e10
    for k in (5,22,63):
        first=a.contrast(h,g,q,np.array([0,0]),k);second=a.contrast(changed,g,q,np.array([0,0]),k)
        for x,y in zip(first,second):np.testing.assert_array_equal(x,y)
    assert a.counts(h,g,q,np.array([0,0])).tolist()==[0,1]


def test_identical_transition_and_state_conditionals_have_zero_contrast():
    h=history();q=pd.DataFrame({'ticker':['A','B'],'date':pd.to_datetime(['2020-01-05','2020-01-05']),'state':[0,0]})
    for k in (5,22,63):
        u,r,B=a.contrast(h,h.state.to_numpy(),q,q.state.to_numpy(),k)
        np.testing.assert_array_equal(u,r);np.testing.assert_array_equal(B,0.)


def test_lag_mapping_and_dividend_protection():
    assert a.LAGS=={306:1,307:5,308:22}
    p=pd.DataFrame({'C':[3.],'M':[2.],'w':[.25],'f_harj':[4.],'L':[8.],'D':[5.]})
    np.testing.assert_allclose(a.old.forecast(p,np.log(2)),[3*(2*(.25*4+.75*8)*2+5)])
