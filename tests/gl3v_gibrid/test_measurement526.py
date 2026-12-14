import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import measurement526 as m
from tests.gl3v_gibrid.test_component522 import example


def test_partition():
    a = np.array([4.,8.,4.,4.,8.,4.])
    y = np.log(2)**2
    np.testing.assert_allclose(m.partition(a,1.),[4*y,1.,2*y,1+2*y,y,1+3*y])
    assert m.partition(a[:1],1.)==[0.,1.,0.,1.,0.,1.]
    for j in range(1,len(a)+1):
        p = m.partition(a[:j],1.)
        assert m.partition(a[:j]*4,1.)==p
        total = 1+sum(np.log(a[1:j]/a[:j-1])**2)
        np.testing.assert_allclose(np.reshape(p,(3,2)).sum(1),total)


def test_days():
    t = pd.to_datetime(['2015-02-01 10:00','2015-02-01 10:10','2015-02-02 10:00',
                        '2015-02-02 10:10','2015-02-03 10:00'])
    bars = pd.DataFrame(dict(timestamp=t,open=1.,close=[1.,2.,1.,2.,2.]))
    a = m.parts(bars)
    assert a['22N'].eq(0.).all() and a['63N'].eq(0.).all()
    bars.loc[4,'close'] = 999.
    pd.testing.assert_frame_equal(a.iloc[:2],m.parts(bars.iloc[:4]),check_exact=True)
    pd.testing.assert_frame_equal(a.iloc[:2],m.parts(bars).iloc[:2],check_exact=True)


def sample():
    p = example()
    for k in m.K:
        c = str(k)
        p[c+'N'] = p.intra*.5
        p[c+'R'] = p.rv-p[c+'N']
    return p


def test_same():
    a = sample()
    t = a.date.iloc[105]
    x,g,z = m.dataset(a)
    for p in (x,g):
        for col in m.Z:
            p[col] = p.above_rv
    pars = m.fit((x,g,z),t)
    v = m.adjust(x[x.date.eq(t)],5,pars)[0]
    for k in m.K:
        np.testing.assert_allclose(v[k],v[0],rtol=1.e-13)
        np.testing.assert_allclose(v[k],v[f'd{k}'],rtol=1.e-13)


def test_cut():
    a = sample()
    cut = a.date.iloc[106]
    def run(p):
        data = m.dataset(p)
        q = data[0].loc[data[0].date.eq(cut)]
        pars = m.fit(data,cut)
        return pd.concat([m.adjust(q,h,pars)[0].set_axis(q.ticker) for h in m.HS])
    p = run(a)
    pd.testing.assert_frame_equal(p,run(a[a.date<=cut]),check_exact=True)
    a.loc[a.date>=cut,m.core.PARTS+['rv']+m.NAMES] *= 10.
    pd.testing.assert_frame_equal(p,run(a),check_exact=True)
