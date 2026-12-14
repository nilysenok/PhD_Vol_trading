from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit249',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi249_251.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    index=pd.MultiIndex.from_product([list(range(17)),pd.date_range('2020-01-01',periods=25)],names=['ticker','tp'])
    p=index.to_frame(index=False).assign(F=1.,rv=1.)
    p.loc[p.ticker.eq(0),'rv']=4.
    return p


def test_exact_log_distance_scale_and_excluded_self():
    q=np.linspace(.5,2.,17);d,w=a.geometry(q)
    np.testing.assert_allclose(d,abs(np.log(q)[:,None]-np.log(q)[None,:]))
    expected=np.exp(-d[0]/(d[0].sum()/16));expected[0]=0
    np.testing.assert_allclose(w[0],expected);np.testing.assert_array_equal(np.diag(w),np.zeros(17))
    _,uniform=a.geometry(np.ones(17));np.testing.assert_array_equal(uniform,np.ones((17,17))-np.eye(17))


def test_22_date_gate_strict_maturity_and_peer_formula():
    p=sample();q=pd.Series(np.linspace(.5,2.,17),index=range(17))
    query=pd.DataFrame({'ticker':[0,0],'date':pd.to_datetime(['2020-01-22','2020-01-23'])})
    Q,G,B=a.response(p,query,q,5)
    np.testing.assert_allclose(Q,[1.,1.]);np.testing.assert_allclose(G,[1.,20/17])
    np.testing.assert_allclose(B,[0.,np.log(27/(22+5*20/17))])


def test_static_geometry_ignores_outcomes_and_future_values():
    p=sample();q=pd.Series(np.linspace(.5,2.,17),index=range(17))
    query=pd.DataFrame({'ticker':[0,1],'date':pd.Timestamp('2020-01-23')})
    changed=p.copy();changed.loc[changed.tp.ge('2020-01-23')&changed.ticker.eq(0),'rv']*=1000
    d0,w0=a.geometry(q);before=a.response(p,query,q,22)
    d1,w1=a.geometry(q);after=a.response(changed,query,q,22)
    np.testing.assert_array_equal(d0,d1);np.testing.assert_array_equal(w0,w1)
    for i in range(3):np.testing.assert_array_equal(before[i],after[i])


def test_incomplete_dates_excluded_and_common_error_is_neutral():
    p=sample();p['rv']=2.
    p=p.drop(p.loc[p.tp.eq('2020-01-01')&p.ticker.eq(16)].index)
    q=pd.Series(np.ones(17),index=range(17))
    query=pd.DataFrame({'ticker':[0,1],'date':pd.Timestamp('2020-01-23')})
    Q,G,B=a.response(p,query,q,63);np.testing.assert_allclose(Q,1.);np.testing.assert_allclose(G,1.);np.testing.assert_allclose(B,0.,atol=1e-14)
    query['date']=pd.Timestamp('2020-01-24')
    Q,G,B=a.response(p,query,q,63);np.testing.assert_allclose(Q,2.);np.testing.assert_allclose(G,2.);np.testing.assert_allclose(B,0.,atol=1e-14)
