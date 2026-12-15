import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, repeat601 as f, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_history():
    panel,names,d = fixture()
    def trial(s):
        return f.features(o.trajectory(s,names,d[70]),d[70:80])
    result = trial(panel)
    changed = panel.copy()
    changed.loc[changed.date>=pd.Timestamp(d[79]),'rv'] = 1.e-20
    for q in (changed,panel[panel.date<pd.Timestamp(d[79])]):
        for a,b in zip(result,trial(q)):
            np.testing.assert_array_equal(a,b)
    ty = np.ones((len(d),17))
    tp,s,r,t,xp = f.mature(panel,names,d,5,ty>0,ty)
    assert d[45] not in tp and d[80] not in tp
    assert (s[tp==d[46],2]==d[40]).all()
    assert (s[tp==d[46],3]==d[41]).all()
    assert (s<tp[:,None]).all()
    assert (xp==1.).all()


def block(start,n=22):
    rng = np.random.default_rng(start)
    d = (start+np.arange(n)).astype('datetime64[D]')
    shape = n,17
    t = rng.normal(size=shape)>0.
    t[:,1] = False
    return d,np.repeat(d[:,None],17,axis=1)-1,rng.exponential(size=shape),t,rng.uniform(.1,.2,shape)


@pytest.mark.parametrize('n',[21,22])
def test_clock(n):
    samples = [block(10,n),block(40,n)]
    flag = samples[0][3]
    cut = np.datetime64(70,'D')
    for s in [samples[:1],samples]:
        pr,rows = f.offsets(s,cut,flag,range(17))
        assert (rows[0]['reason']=='ok')==(n==22 and len(s)==2)
        if rows[0]['reason']!='ok':
            assert all((v==1.).all() for v in pr.values())
        else:
            assert not rows[1]['active'] and rows[1]['eta']==0.
            for k in ('H','S0','S','L'):
                np.testing.assert_array_equal(pr[k][:,1],np.repeat(pr['R'][1],n))
            assert pr['D'].mean()==pytest.approx(pr['DM'].mean())
    with pytest.raises(ValueError):
        f.offsets(samples,samples[1][0][-1],flag,range(17))
    if n==22:
        with pytest.raises(ValueError):
            f.offsets(samples[::-1],cut,flag,range(17))


def test_reproducibility():
    a = np.arange(17)-8.
    b = a*a
    _,u,l,_ = f.repeat(a,a)
    assert l==1. and not u.any()
    assert f.repeat(a,-a)[2]==0.
    t,u,l,_ = f.repeat(a,b)
    assert np.mean(t*u)==pytest.approx(0.,abs=1.e-12)
    z = [block(10),block(50)]
    for q in z:
        q[2][:] = 0.
        q[3][:] = True
    p,stats = f.offsets(z,np.datetime64(80,'D'),z[0][3],range(17))
    assert all((v>0).all() for v in p.values())
    assert all(r['theta']==0. and r['eta']==0. for r in stats)


def test_gain():
    q = [block(10),block(50)]
    u = q[0]
    params,rows = f.offsets(q,np.datetime64(90,'D'),u[3],range(17))
    forecasts = f.issue(u[4],u[4],params)
    assert tuple(forecasts)==f.RULES
    y = u[2]*u[4]
    for k,parent in [('R','F'),('D','R'),('S','H')]:
        a = next(o.gains(u[0],u[1],y,forecasts,[(k,parent)]))
        assert a['gain']==pytest.approx(a['pos']+a['neg'])
