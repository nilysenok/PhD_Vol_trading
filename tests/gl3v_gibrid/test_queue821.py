import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue821 as r,screen821


def test_single_date():
    x=np.array([[1.,0,0],[1.,0,0],[-1.,0,0],[-1.,0,0]])
    rho=np.array([1.5,2.,1.,1.])
    m=np.ones(4)
    h,d,b,p,c=r.personal(x,rho,np.arange(4),m)
    assert b[0]>p[0]>0
    np.testing.assert_array_equal(b,c)
    assert not r.personal(x,rho,np.zeros(4),m)[3].any()
    assert not r.personal(x,m,np.arange(4),m)[2].any()
    assert r.price(x,rho,np.arange(4),p,d,h,'P')[0]<0
    assert r.price(x,rho,np.arange(4),-b,d,h,'M')[0]>0
    assert abs(r.project(np.ones(3)*100,22)).sum()==pytest.approx(.5)


def test_paired_dates():
    s=np.ones(11,int)
    v=np.full(11,23)
    v[-1]=24
    rho=np.arange(11)+1.
    m,paired=r.peers(s,v,rho)
    assert paired.sum()==10 and not paired[-1]
    assert m[-1]==1 and m[0]==6 and m[9]==5
    s[0]=0
    assert not r.peers(s,v,rho)[1].any()


def sample():
    rng=np.random.default_rng(821)
    n=48
    s=np.tile(np.arange(n),17).astype('datetime64[D]')
    v=s[:,None]+np.array([1,5,22])
    a=rng.uniform(-1,1,(len(s),25))
    j=np.repeat(np.arange(17),n)
    y=rng.exponential(size=(len(s),3))
    raw=rng.uniform(-1,1,(2,17,25))
    return [(s,v,j,a,y)],v.max()+1,raw,np.ones(raw.shape[:2],bool)


def test_date_guard_and_cold():
    old,cut,z,ok=sample()
    cold=r.observations([],cut,z,ok)
    meta,_,active,state=r.train(cold,0,range(17))
    assert not active and meta['common']==0
    assert all((a==1).all() for a in r.issue(state,range(17),np.ones(ok.shape))[0].values())
    with pytest.raises(ValueError):
        r.observations(old,cut-1,z,ok)
    old[0][1][0,1]=cut
    with pytest.raises(ValueError):
        r.observations(old,cut,z,ok)


def test_no_future_and_transfer():
    hist,cut,z,ok=sample()
    ok[0,2]=False
    a=r.observations(hist,cut,z,ok)
    first=r.observations(hist,cut,z[:1],ok[:1])
    z[1]=100.
    altered=r.observations(hist,cut,z,ok)
    for k in range(3):
        data,rows,ready,state=r.train(a,k,range(17))
        assert ready and data['active_names']==data['common']==17
        b=state[1]
        np.testing.assert_allclose(17*b['A']-b['D'],16*b['M'],atol=1.e-14)
        full,stats=r.issue(state,range(17),np.ones(ok.shape))
        assert len(stats)==85
        assert all(w['delta']<=w['bound']+1.e-11 and w['norm']<=.5+1.e-12 for w in stats)
        assert all(w['delta']<=1.e-11 for w in stats if w['rule'] in 'DP')
        for q in (first,altered):
            t=r.train(q,k,range(17))[-1]
            trial,_=r.issue(t,range(17),np.ones(t[0].shape[:2]))
            for rule in r.RULES:
                assert full[rule][0,2]==1.
                np.testing.assert_array_equal(full[rule][0],trial[rule][0])


def test_synthetic_score(monkeypatch):
    hist,cut,z,ok=sample()
    state=r.train(r.observations(hist,cut,z,ok),2,range(17))[-1]
    parent=np.ones(ok.shape)
    issued=r.issue(state,range(17),parent)
    monkeypatch.setattr(screen821.p,'query',lambda *_:dict(t=ok.astype(int)))
    out={k:[] for k in ('ledger','groups','fit','effects','days')}
    buffer=io.BytesIO()
    screen821.score(dict(h=22),out,issued,buffer,list('ABCDEFGHIJKLMNOPQ'),
                    np.arange(2).astype('datetime64[D]'),parent*1.1,None,pd.DataFrame(),
                    dict.fromkeys(r.prior.RULES,parent),True)
    assert len(buffer.getvalue())==10*2*17*8
    assert len(out['days'])==6 and len(out['effects'])==5
