import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import transfer527 as m
from tests.gl3v_gibrid.test_break525 import example


def test_priors():
    b = {(i,h):(.2,.1) for i in 'ABC' for h in m.HS}
    np.testing.assert_allclose(list(m.centers('A',1,b).values()),.2)
    b['C',1] = (-.2,0.)
    b['C',22] = (-.7,.3)
    p = m.centers('A',1,b)
    assert p[0]==0. and p[63]==.2 and 0<p[5]<.2
    b['A',1] = (1.,0.)
    assert m.centers('A',1,b)==p
    del b['C',22]
    assert m.centers('A',1,b)[5]==p[0]
    assert set(m.centers('A',1,{}).values())=={0.}


def test_influence():
    z = np.linspace(-.4,.4,90)
    q = np.arange(90)//30
    r = np.exp(.5*z)
    g = m.solve(z,r,0.)
    assert 0<g<m.solve(z,r,.5)<.51
    assert m.reliability(z,r,q,1.)==m.reliability(z,r,q,0.)==0.
    a = r*np.exp(-g*z)
    updates = []
    for j in range(3):
        keep = q!=j
        derivative = 22*g+(z[keep]*(1-a[keep])).sum()
        updates.append(-derivative/(22+sum((z[keep]**2)*a[keep])))
    t = sum(a*z*z)
    expected = t/(t+22)*g*g/(g*g+2*np.var(updates))
    np.testing.assert_allclose(m.reliability(z,r,q,g),expected)


def test_cut():
    p = example()
    t = p.date.iloc[106]
    def run(a):
        u = m.initial.dataset(a)
        q = u[0].loc[u[0].date.eq(t)]
        model = m.fit(u,t)
        first = m.initial.fit(u,t)
        results = []
        for h in m.HS:
            v = m.adjust(q,h,model)[0]
            np.testing.assert_allclose(v[0],m.initial.adjust(q,h,first)[0][22],rtol=1.e-14)
            results.append(v.set_axis(q.ticker))
        return pd.concat(results)
    v = run(p)
    pd.testing.assert_frame_equal(v,run(p[p.date<=t]),check_exact=True)
    p.loc[p.date>=t,'rv'] *= 1.e8
    pd.testing.assert_frame_equal(v,run(p),check_exact=True)
    assert (v[22]!=v[0]).any()
