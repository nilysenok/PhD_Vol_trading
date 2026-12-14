from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit303',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi303_305.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def test_nth_mature_h1_state_not_current_target_or_other_horizon():
    h1=pd.DataFrame({'ticker':['A']*30,'tp':pd.date_range('2020-01-02',periods=30),'state':np.arange(30)%8})
    q=pd.DataFrame({'ticker':['A'],'date':[h1.tp.iloc[24]],'state':[7]})
    for lag,j in ((1,23),(5,19),(22,2)):
        assert a.transition(h1,q,lag).tolist()==[8*(int(h1.state.iloc[j])&3)+7]
        different=q.assign(state=2,tp=pd.Timestamp('2099-01-01'))
        assert (a.transition(h1,different,lag)//8).tolist()==(a.transition(h1,q,lag)//8).tolist()


def test_strict_maturity_paper_isolation_and_cold_sentinel():
    h1=pd.DataFrame({'ticker':['A','B'],'tp':pd.to_datetime(['2020-01-03','2020-01-01']),'state':[7,0]})
    q=pd.DataFrame({'ticker':['A','A','C'],'date':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-04']),'state':[4,4,0]})
    assert a.transition(h1,q,1).tolist()==[36,28,32]
    assert a.transition(h1,q,5).tolist()==[36,36,32]
    shuffled=h1.iloc[::-1].reset_index(drop=True)
    np.testing.assert_array_equal(a.transition(h1,q,1),a.transition(shuffled,q,1))


def sample():
    return pd.DataFrame({'ticker':['A','B','A'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-03']),
                         'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),'rv':[2.,3.,8.],a.BASE:[1.]*3})


def test_market_prior_17_personal_prior_k_only_same_transition_and_mature_targets():
    h=sample();q=pd.DataFrame({'ticker':['A','A','B','A'],'date':pd.to_datetime(['2020-01-04','2020-01-05','2020-01-05','2020-01-05'])})
    d,u,B=a.update(h,np.array([0,0,1]),q,np.array([0,0,0,1]),5)
    np.testing.assert_allclose(d,[1/18,3/19,3/19,0.])
    np.testing.assert_allclose(u,[(1+5/18)/6,(1+15/19)/6,(2+15/19)/6,0.])
    np.testing.assert_allclose(B,np.log1p(u))
    changed=h.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']=1e10
    d2,u2,B2=a.update(changed,np.array([0,0,1]),q.iloc[:1],np.array([0]),5)
    np.testing.assert_array_equal(B[:1],B2)


def test_future_h1_state_and_future_group_targets_do_not_change_past():
    h=pd.MultiIndex.from_product([['A','B'],pd.date_range('2020-01-01',periods=8)],names=['ticker','date']).to_frame(index=False)
    h['tp']=h.date+pd.Timedelta(days=1);h['state']=0;h[a.BASE]=1.;h['rv']=2.
    q=h[['ticker','date','state']].copy();cut=pd.Timestamp('2020-01-06')
    changed=h.copy();changed.loc[changed.tp.ge(cut),['rv','state']]=[1e9,3]
    hg=a.transition(h,h,1);cg=a.transition(changed,changed,1)
    groups=a.transition(h,q,1);other=a.transition(changed,q,1);mask=q.date.le(cut)
    np.testing.assert_array_equal(groups[mask],other[mask])
    for k in (5,22,63):
        original=a.update(h,hg,q,groups,k);mutated=a.update(changed,cg,q,other,k)
        assert np.any(original[2][mask]>0)
        for x,y in zip(original,mutated):np.testing.assert_array_equal(x[mask],y[mask])


def test_response_clip_and_log_bound_and_preserved_dividends():
    h=sample();h['rv']=1e9;g=np.zeros(len(h),int);q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2021-01-01')]})
    d,u,B=a.update(h,g,q,np.array([0]),5)
    np.testing.assert_allclose(d,[21/20]);assert B[0]==np.log(2)
    many=pd.DataFrame({'ticker':['A']*100,'tp':pd.date_range('2000-01-01',periods=100),'rv':[1e-12]*100,a.BASE:[1.]*100})
    d,u,B=a.update(many,np.zeros(100,int),q,np.array([0]),5);assert B[0]==-np.log(2)
    p=pd.DataFrame({'C':[3.],'M':[2.],'w':[.25],'f_harj':[4.],'L':[8.],'D':[5.]})
    np.testing.assert_allclose(a.forecast(p,np.log(2)),[3*(2*(.25*4+.75*8)*2+5)])


def test_cold_group_can_learn_its_own_mature_errors_and_missing_group_is_neutral():
    h=sample();q=pd.DataFrame({'ticker':['A','C'],'date':pd.to_datetime(['2020-01-04','2020-01-04'])})
    d,u,B=a.update(h,np.array([32,0,32]),q,np.array([32,39]),22)
    assert d[0]>0 and u[0]>0 and B[0]>0
    assert d[1]==u[1]==B[1]==0
