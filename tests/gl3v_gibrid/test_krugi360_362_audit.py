from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked360',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi360_362_early.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def history():
    return pd.DataFrame(dict(ticker=['A']*6,date=pd.date_range('2014-01-01',periods=6),rv=[2.]*6,jump=[0.,.9,1.,2.,-1.,3.],rsv_neg=[1.,1.1,1.,1.1,0.,0.]))


def test_360_boundaries_invalid_jump_and_last_valid():
    raw=history();h=a.history_states(raw,360)
    assert h.g.tolist()==[0,1,2,2]
    query=pd.DataFrame(dict(ticker=['A']*4,date=pd.to_datetime(['2014-01-01','2014-01-03','2014-01-11','2014-01-12'])))
    g,date=a.attach(query,h,360)
    np.testing.assert_array_equal(g,[-1,1,2,-1]);assert date[-1]==np.datetime64('2014-01-04')


def test_362_jump_boolean_then_strict_negative_half():
    h=a.history_states(history(),362)
    assert h.g.tolist()==[0,3,2,3]
    raw=history();raw.loc[0,'rsv_neg']=np.nan
    assert len(a.history_states(raw,362))==3


def test_361_requires_all17_valid_and_groups_counts():
    rows=[]
    for i,k in enumerate([0,1,2,5,6]):
        for j in range(17):rows.append(dict(ticker=str(j),date=pd.Timestamp('2014-01-01')+pd.Timedelta(days=i),rv=2.,jump=1. if j<k else 0.,rsv_neg=0.))
    raw=pd.DataFrame(rows);h=a.history_states(raw,361);assert h.g.tolist()==[0,1,2,2,3]
    raw.loc[(raw.date.eq('2014-01-04'))&raw.ticker.eq('16'),'rv']=0.
    raw=raw.loc[~(raw.date.eq('2014-01-05')&raw.ticker.eq('16'))]
    assert a.history_states(raw,361).g.tolist()==[0,1,2]


def test_future_values_and_same_day_do_not_change_earlier_state():
    raw=history();q=pd.DataFrame(dict(ticker=['A']*2,date=pd.to_datetime(['2014-01-03','2014-01-04'])))
    for n in (360,362):
        expected=a.attach(q,a.history_states(raw,n),n)
        changed=raw.copy();changed.loc[changed.date.ge('2014-01-04'),['rv','jump','rsv_neg']]=[10.,0.,9.]
        got=a.attach(q,a.history_states(changed,n),n)
        np.testing.assert_array_equal(expected[0],got[0]);np.testing.assert_array_equal(expected[1],got[1])


def sample():
    return pd.DataFrame(dict(ticker=['A','A','B'],g=[0,-1,0],y=[1.,20.,2.],B=[1.,1.,1.],target_jump=[0.,20.,1.]))


def test_cap_mean_zero_frequency_and_positive_size_separate():
    m=a.train(sample(),360)
    #R=(1,8,2),J=(0,8,1),C=(1,0,1)
    np.testing.assert_allclose(m['prior'],[2/3,2/3,4.5])
    #g0 excludes -1, but uses global prior containing its positive jump.
    np.testing.assert_allclose(m['groups']['0'],[(2+17*2/3)/19,(1+17*2/3)/19,(1+17*4.5)/18])
    table=pd.DataFrame(m['table']).set_index(['ticker','g'])
    z=table.loc['A',-1];np.testing.assert_allclose([z.C0,z.P0,z.S0],[(1+22*2/3)/24,(1+22*2/3)/24,(8+22*4.5)/23])
    np.testing.assert_array_equal(z[['C0','P0','S0']],z[['C1','P1','S1']])


def test_log_increments_telescope_and_missing_g_is_zero():
    q=sample();m=a.train(q,360);T=a.totals(q,m);x=np.log(T[:,1:]/T[:,:-1])
    np.testing.assert_allclose(x.sum(axis=1),np.log(T[:,3]/T[:,0]),atol=2e-16)
    np.testing.assert_array_equal(x[q.g.eq(-1)],0.)
    #No positive jumps => S=0 for global/group/paper, all totals positive.
    q.target_jump=0.;z=a.train(q,360);assert z['prior'][2]==0.;assert (a.totals(q,z)>0).all()


def test_split_checks_both_origin_and_target_year_and_maturity():
    p=pd.DataFrame(dict(date=pd.to_datetime(['2015-12-01','2015-12-30','2016-01-01','2016-12-30','2017-01-01']),tp=pd.to_datetime(['2015-12-02','2016-01-02','2016-01-04','2017-01-03','2017-01-03'])))
    tr,va=a.early.split(p,2016);assert tr.index.tolist()==[0] and va.index.tolist()==[2]


def test_frozen_zero_net_steps_exactly_cancel_and_gate_blocks_real_history():
    p=Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi360_362.py'
    spec=importlib.util.spec_from_file_location('checked360eval',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    T=np.array([[1.,2.,3.,1.],[2.,2.,2.,2.],[1.,2.,3.,4.]])
    x=m.log_steps(T)
    np.testing.assert_array_equal(x[:2].sum(axis=1),0.)
    np.testing.assert_allclose(x.sum(axis=1),np.log(T[:,3]/T[:,0]),atol=2e-16)
    import pytest
    with pytest.raises(AssertionError):m.history('full',361)
