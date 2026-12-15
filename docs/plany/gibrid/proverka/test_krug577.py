"""Synthetic K580 only: balanced target-date panels, exposures and time separation."""
import numpy as np
import pandas as pd
import pytest
import krug577 as m
NAMES=tuple(f'n{i:02}' for i in range(17))


def sample(L=80,lag=2):
    rng=np.random.default_rng(577);dates=pd.date_range('2015-02-01',periods=L)
    cells=[]
    for t,v in enumerate(dates):
        x=t%2;B=.5+rng.random(17)
        y=np.exp(rng.normal(0,.35,17))*(1+x*np.linspace(-.2,.3,17));J=y*rng.uniform(0,.8,17)
        g=pd.DataFrame(dict(ticker=NAMES,date=v-pd.Timedelta(days=1),feature_source=v-pd.Timedelta(days=lag),h=1,tp=v,rv=y,target_jump=J,B=B,x5=x,dfrac=rng.random(),afrac=rng.random(),cover=.8)).set_index('ticker')
        cells.append((v,g))
    return cells


def test_common_target_requires_s_and_u_and_all_names():
    cells=sample(6);z=pd.concat([g.reset_index() for _,g in cells],ignore_index=True)
    assert len(m.make_panel(z,NAMES))==6
    missing=z.drop(index=0);assert len(m.make_panel(missing,NAMES))==5
    changed=z.copy();changed.loc[0,'date']-=pd.Timedelta(days=1);changed.loc[0,'feature_source']-=pd.Timedelta(days=1)
    assert len(m.make_panel(changed,NAMES))==5
    changed=z.copy();changed.loc[0,'feature_source']-=pd.Timedelta(days=1)
    assert len(m.make_panel(changed,NAMES))==5
    changed=z.copy();changed.loc[0,'dfrac']+=.01
    with pytest.raises(AssertionError):m.make_panel(changed,NAMES)


def test_gap_is_u_not_s_and_21_vs_22_second_dates():
    for L,live,nsecond in [(46,False,21),(48,True,22)]:
        cells=sample(L,lag=2);v=m.procedure(cells,True,NAMES)
        q=v[5,'P',NAMES[0]]
        assert q['beta'][2]==nsecond and q['live']==live
        if not live:np.testing.assert_array_equal(q['beta'][5:13],0)
    cells=sample(80,lag=24);v=m.procedure(cells,True,NAMES)
    # First half ends at index39. Only indices64..79 have u strictly later.
    assert v[5,'P',NAMES[0]]['beta'][2]==16
    v=m.procedure(sample(42),True,NAMES);assert v[5,'P',NAMES[0]]['beta'][1]==21


def test_insufficient_names_keep_counts_but_zero_parameters():
    out=m.procedure(sample(),False,NAMES)
    for c in out.values():
        assert not c['live'];np.testing.assert_array_equal(c['beta'][5:13],0)
        np.testing.assert_array_equal(c['values'],1)


def test_second_half_changes_not_exposure():
    cells=sample();a=m.procedure(cells,True,NAMES)
    changed=[(v,g.copy()) for v,g in cells]
    for _,g in changed[40:]:g.rv*=5;g.target_jump*=5;g.dfrac=.01;g.afrac=.99
    b=m.procedure(changed,True,NAMES)
    for key in a:np.testing.assert_array_equal(a[key]['beta'][6:9],b[key]['beta'][6:9])
    assert any(a[key]['beta'][9]!=b[key]['beta'][9] for key in a)


def test_loading_zeros_and_conditional_ridge():
    Y=np.ones((30,17));J=np.zeros_like(Y);X=np.ones((30,3))
    a=m.loads(Y,J,X)
    for v in a.values():np.testing.assert_array_equal(v,0)
    rng=np.random.default_rng(1);Y=np.exp(rng.normal(size=(30,17)));J=Y*.2;X=rng.normal(size=(30,3))
    own=m.loads(Y,J,X)[63];Z=X-X.mean(0)
    for i in range(17):
        r=Y[:,i]/Y[:,i].mean();r-=r.mean()
        aug=np.vstack([Z,np.sqrt(22)*np.eye(3)]);target=np.r_[r,np.zeros(3)]
        ref=np.linalg.lstsq(aug,target,rcond=None)[0][0]
        assert abs(own[i]-ref)<1e-14


def test_same_normalized_response_exactly_no_personal_update():
    cells=sample();first=cells[:40]
    Y=np.stack([g.rv for _,g in first]);B=np.stack([g.B for _,g in first]);ell=(22+(Y/B).sum(0))/(22+40)
    # The implementation uses stable sums, make ell match that mathematical source.
    ell=np.array([(22+m.fsum(Y[:,i]/B[:,i]))/62 for i in range(17)])
    changed=[(v,g.copy()) for v,g in cells]
    for _,g in changed[40:]:g.B=1.;g.rv=ell*(1+g.x5.iloc[0]);g.target_jump=0.
    out=m.procedure(changed,True,NAMES)
    for c in out.values():np.testing.assert_array_equal(c['values'],1)


def test_orthogonality_and_direct_augmented_two_way_regression():
    cells=sample();out=m.procedure(cells,True,NAMES)
    second=[(v,g) for v,g in cells[40:] if g.feature_source.iloc[0]>cells[39][0]]
    x=np.array([g.x5.iloc[0] for _,g in second]);p=x.mean();z=np.array([out[5,'P',t]['beta'][8] for t in NAMES]);ell=np.array([out[5,'P',t]['beta'][6] for t in NAMES])
    r=np.stack([(g.rv.to_numpy()/g.B.to_numpy())/ell for _,g in second])
    L=(x-p)[:,None]*z[None,:]
    np.testing.assert_allclose(L.sum(0),0,atol=1e-12);np.testing.assert_allclose(L.sum(1),0,atol=1e-12)
    n=len(x);m0=len(NAMES)
    A=np.column_stack([np.tile(np.eye(m0),(n,1)),np.repeat(np.eye(n),m0,axis=0),L.ravel()])/np.sqrt(m0)
    penalty=np.zeros(A.shape[1]);penalty[-1]=np.sqrt(22)
    fit=np.linalg.lstsq(np.vstack([A,penalty]),np.r_[r.ravel()/np.sqrt(m0),0.],rcond=None)[0]
    assert abs(fit[-1]-out[5,'P',NAMES[0]]['beta'][11])<1e-13


def test_permutation_and_common_cap():
    cells=sample();base=m.procedure(cells,True,NAMES);reverse=NAMES[::-1]
    swapped=[(v,g.loc[list(reverse)]) for v,g in cells]
    other=m.procedure(swapped,True,reverse)
    for key in base:np.testing.assert_allclose(base[key]['beta'],other[key]['beta'],rtol=1e-12,atol=1e-14)
    t=np.linspace(-10,10,17);lam,values=m.cap(t,.2)
    assert lam<1 and np.min(values)>=.5-1e-14
    np.testing.assert_allclose(values.mean(1),1.,atol=1e-14)


def test_constant_second_state_keeps_loads_but_no_action():
    cells=sample()
    for _,g in cells[40:]:g.x5=1
    out=m.procedure(cells,True,NAMES)
    for c in out.values():
        assert c['live'] and c['beta'][5]==1
        np.testing.assert_array_equal(c['values'],1)
    assert any(c['beta'][7]!=0 for c in out.values())


def test_fixed_query_unaffected_by_future_training_or_other_queries(monkeypatch):
    monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    names=m.TICKERS;co={};jobs={}
    for i,t in enumerate(names):
        d={}
        for k in m.K:
            for name in ('P','T','V'):d[k,name]=dict(values=np.array([.9,1.1]),contrast=.2)
        jobs[1,t]=dict(level=1.,co=d)
    q=pd.DataFrame(dict(ticker=list(names),date=pd.Timestamp('2016-01-02'),tp=pd.Timestamp('2016-02-02'),h=1,B=1.,x5=1.,e=1.))
    model=({},jobs,{})
    expected=m.predict(q,model,True)
    changed=q.copy();changed.tp=pd.NaT
    for a,b in zip(expected,m.predict(changed,model,True)):np.testing.assert_array_equal(a,b)
    only=q.iloc[[0]].copy()
    for a,b in zip(expected,m.predict(only,model,True)):np.testing.assert_array_equal(a[:1],b)


def test_guards():
    for end in ('2016-12-31','2018-12-31','2019-12-31','2026-03-02'):
        with pytest.raises(AssertionError):m.read_raw(end)
        with pytest.raises(AssertionError):m.markets(end)



def test_full_fit_future_labels_removed_queries_fixed(monkeypatch):
    monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
    monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    cells=sample(90);rename=dict(zip(NAMES,m.TICKERS))
    p=pd.concat([g.rename(index=rename).reset_index() for _,g in cells],ignore_index=True)
    for c in m.FIELDS:
        if c not in p:p[c]=1. if c in ('N','e') else 0.
    cut=cells[70][0];query=p[p.date.ge(cut)].copy().reset_index(drop=True)
    ref=m.predict(query,m.fit(p,cut),True)
    changed=p.copy();future=changed.tp.ge(cut)
    changed.loc[future,['rv','target_jump','B','x5','dfrac','afrac','cover']]=[1e9,0.,10.,0.,.9,.9,.9]
    for hist in (p[p.tp.lt(cut)],changed):
        got=m.predict(query,m.fit(hist,cut),True)
        for a,b in zip(ref,got):np.testing.assert_array_equal(a,b)
