"""K563. Synthetic causality, boundary behaviour and borrowing."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import size560 as m


def example():
    s = np.random.default_rng(42)
    g = pd.DataFrame(s.random((150,len(m.mass.FIELDS))),columns=m.mass.FIELDS)
    g['date'] = pd.date_range('2015-01-01',periods=len(g))
    g['tp'] = g.date+pd.Timedelta(days=22)
    g['jump'] = np.where(g.index%4,2.*g.mass,0.)
    return g.assign(y=g.jump+.5,B=1.,ticker='X',drop_train=False,h=22)


def test_delay_and_truncation():
    g = example()
    cut = g.tp.iloc[90]
    def run(df):
        ready = m.mem.mature((None,df,None),cut)
        rows = {'X':m.estimate(ready)}
        m.finish(rows)
        return rows['X'][1]
    ref = run(g)
    q = g.iloc[90:95].copy()
    g.loc[g.tp>=cut,['y','jump','mass','coupling']] = 9999.
    for state in [run(g),run(g[g.tp<cut].copy())]:
        assert len(state['fits'])==11 and state['active']
        for k in m.K:
            a = m.scales(q,ref,k)
            for label,x in m.scales(q,state,k).items():
                np.testing.assert_array_equal(x,a[label])
                assert (x>=0).all()


@pytest.mark.parametrize('d',[.25,1.,2.])
def test_tail_cases(d):
    g = example().assign(jump=lambda x:(x.jump>0.)*d,y=d+1.)
    fit = {'X':m.estimate(g)}
    m.finish(fit)
    s = fit['X'][1]
    assert s['r']==float(d>1.)
    assert s['A']==s['M']+s['r']*s['L']
    out = m.scales(g,s,63)
    np.testing.assert_allclose(out['P'],s['d']/s['q'])
    np.testing.assert_array_equal(out['P'],out['V'])
    np.testing.assert_array_equal(out['rate'],np.full(len(g),float(d>1.)))


def test_borrowing():
    g = example()
    def model(x):
        rows = {'X':m.estimate(x),'Y':m.estimate(g)}
        m.finish(rows)
        return rows['X'][1],rows['Y'][1]
    x,y = model(g.assign(jump=g.jump/3.))
    assert x['parent']==y['G']/(22.+y['H']) and x['parent']!=0.
    assert y['parent']==x['G']/(22.+x['H'])
    assert model(g.assign(mass=1.))[0]['parent']==0.
    assert model(g.assign(jump=0.))[1]['parent']==0.
    assert model(g.assign(jump=g.y))[1]['parent']==0.
    assert m.estimate(g.iloc[:21])==(21,None)
    assert not m.estimate(g.assign(jump=(g.index<21)*.1))[1]['active']
    assert m.estimate(g.assign(jump=(g.index<22)*.1))[1]['active']
    params,beta,res = x['fits'][22,'P']
    use = g[g.jump.gt(0)]
    z = m.normalize(use[m.fields(22,'P')].to_numpy(),params)[0]
    target = use.jump.to_numpy()/3.-x['d']/x['q']
    prior = np.zeros(len(beta))
    prior[-1] = x['parent']
    direct = np.linalg.lstsq(np.vstack([z,np.eye(len(beta))*np.sqrt(22)]),
                             np.r_[target,prior*np.sqrt(22)],rcond=None)[0]
    np.testing.assert_allclose(direct,beta,atol=1.e-14)
    assert res<1.e-10
