import numpy as np
from models_v2.gl3v.gibrid import queue794 as r


def group(j):
    k=np.arange(80)
    z=np.stack([k/80,.2*np.sin(k+j)],axis=1)
    days=np.datetime64('2015-03-01')+(k+j)[:,None]+np.r_[-np.arange(23),4]
    return z,days,1.5-z[:,0]


def test_common_dates():
    rows=[r.group_stats(*group(j)) for j in range(10)]
    a,b=r.center(rows)
    days=np.unique(np.concatenate([g['keys'] for g in rows]))
    gradients=[np.mean([g['A'][0] for g in rows],axis=0)]
    for day in days:
        grads=[]
        for j,g in enumerate(rows):
            use=(group(j)[1]!=day).all(axis=1)
            grads.append((g['x'][use]*(1.-g['rho'][use,None])).sum(0))
        gradients.append(np.mean(grads,axis=0))
    K=np.mean([g['K'] for g in rows],axis=0)
    np.testing.assert_allclose(a,r.solve(np.array(gradients),K),atol=1.e-13)
    np.testing.assert_allclose(b,r.solve(np.array(gradients[:1]),K),atol=1.e-13)
    assert not np.any(r.center(rows[:8]))


def test_shift():
    g=r.group_stats(*group(0))
    ts,info=r.personal(g,r.ZERO,r.ZERO,r.ZERO)
    for k in ['L','F']:
        np.testing.assert_array_equal(ts[k],ts['N'])
    assert len(ts)==len(r.LABELS)==8 and 'P' not in ts and 'P_F' in ts
    shifted,_=r.personal(g,r.ZERO,np.array([-.1,0]),np.array([.05,0]))
    assert not np.array_equal(shifted['L'],shifted['N'])
    t,f=r.blend(g['A'],g['K'],ts['U'],-ts['U'])
    assert f==0
    np.testing.assert_array_equal(t,ts['U'])
    for k,v in info.items():
        assert v['budget']<=.25


def test_recipient():
    rows=list(zip(*(group(j) for j in range(17))))
    i=np.repeat(np.arange(17),80)
    z,d,y=map(np.concatenate,rows)
    raw=np.full((2,17,4),1,dtype='i8')
    raw[0,:,0]=0
    def run(rho):
        pred,_,params=r.apply((i,z,d,rho),raw,np.ones((2,17)),range(17))
        assert all((p[0]==1).all() for p in pred.values())
        return {p['rule']:(p['t1'],p['t2']) for p in params if p['ticker']==0}
    p=run(y)
    q=run(np.where(i==0,1.,y))
    assert p['O']==q['O'] and p['P_F']==q['P_F'] and p['U']!=q['U']
