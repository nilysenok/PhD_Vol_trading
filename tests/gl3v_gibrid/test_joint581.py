import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from models_v2.gl3v.gibrid import joint581 as m


def test_exact_gradient_and_scalar_solution():
    tasks = [(1,'a'),(1,'b'),(5,'a'),(22,'a')]
    w = np.array([[10.,9.],[8.,15.],[2.,5.],[90.,130.]])
    a = w*np.array([[1.,2.],[0,0],[1.,0.],[8.,.3]])
    z = np.zeros(4)
    d = np.arange(2)-w[:,1,None]/w.sum(1,keepdims=True)
    coef = m.solve(tasks,z,w,a,'T')
    for j in range(len(coef)):
        def grad(x):
            return sum(d[j]*(w[j]-a[j]*np.exp(-d[j]*x)))+22*x
        assert coef[j]==pytest.approx(brentq(grad,-20.,20.,xtol=1.e-14),abs=1.e-13)
    point = np.array([-.21,.37,.31,-.4])
    _,b,h = m.objective(point,d,w,a,np.eye(4))
    assert np.linalg.eigvalsh(h).min()>=22.-1.e-12
    for j,axis in enumerate(np.eye(4)):
        lo,hi = [m.objective(point+sgn*axis*1.e-5,d,w,a,np.eye(4))[0] for sgn in (-1,1)]
        assert (hi-lo)/2.e-5==pytest.approx(b[j],abs=1.e-7)


def test_geometry_and_masses():
    tasks = [(1,'a'),(1,'b'),(5,'a'),(22,'a')]
    z = np.zeros(4)
    q,r = m.geometry(tasks,z,63)
    v = np.log([1.,2.,5.,22.])
    np.testing.assert_allclose(m.mv(r,v),v,atol=1.e-14)
    assert np.linalg.matrix_rank(r-np.eye(4))==1
    assert m.geometry(tasks,z,22)[0].shape==(4,3)
    assert m.geometry(tasks[:2],z[:2],5)[0].shape==(2,2)
    assert m.geometry(tasks[:2],z[:2],22)[0].shape==(2,1)
    w = np.array([[1.,19.],[6.,5.],[4.,20.],[4.,6.]])
    a = w*np.array([[1.,4.],[1,0],[1.,0.],[1.,2.]])
    np.testing.assert_allclose(m.solve(tasks,z,w,a,22),m.solve(tasks,z,w,a,'V'),atol=1.e-13)
    for mode in ('V','T',5,22,63):
        assert np.isfinite(m.solve(tasks,z,w,a,mode)).all()


def test_maturity_and_weights():
    ts = pd.date_range('2015-01-01',periods=33)
    rows = []
    result = {}
    for h,ticker in [(1,'a'),(5,'a'),(1,'b'),(22,'c')]:
        for j,t in enumerate(ts):
            if ticker=='b' and j==0:
                continue
            rows.append((h,ticker,t,t-pd.Timedelta(days=h),1.,0. if j==3 else j+1.,
                         1.,j%2 if ticker!='c' else 1,False))
        result[h,ticker] = (None,None,(30,(.5,.5,{5:30},{})))
    frame = pd.DataFrame(rows,columns='h ticker tp date B y ranks_ready down_joint drop_train'.split())
    def match(g):
        return m.matched(m.runner.mem.mature((None,g),ts[-2]),result)
    g = match(frame)
    assert set(g.ticker)=={'a','b'}
    assert g.tp.max()==ts[-3]
    assert g[g.tp==ts[0]].w.eq(.5).all()
    assert g[(g.tp==ts[1])&g.ticker.eq('a')].w.eq(.25).all()
    np.testing.assert_allclose(g.groupby('tp').w.sum(),1.)
    frame.loc[frame.tp>=ts[-2],'y'] = 1.e8
    pd.testing.assert_frame_equal(match(frame),g)
    pd.testing.assert_frame_equal(match(frame[frame.tp<ts[-2]]),g)
    load = pd.DataFrame({'size':[10,11],'sum':[1,1],'z':[.2,-.2]},index=['a','b'])
    coeff = m.assemble(g,load)
    assert len(coeff)==3 and m.assemble(g.iloc[:0],load)=={}
    for job,solutions in coeff.items():
        assert len(solutions)==9
        for key,value in solutions.items():
            b = value[1]
            assert abs(b[3]*b[7]-b[4]*(1.-b[7]))<1.e-13
            assert np.all(b[8:10]>0.)


def test_exposure_past_only():
    x = pd.DataFrame({'ticker':list('ABCDEFGHIJKLMNOPQ')*2,
                      'date':[pd.Timestamp('2014-09-30')]*17+[m.runner.START]*17,
                      'ranks_ready':1.,'joint_signed':[1.,0.]*17})
    a = m.exposure(x)
    pd.testing.assert_frame_equal(a,m.exposure(x.iloc[:17]))
    assert a['size'].eq(1).all() and abs(a.z.sum())<1.e-13
    x.loc[x.date.ge(m.runner.START),'joint_signed'] = np.nan
    pd.testing.assert_frame_equal(a,m.exposure(x))


def test_query_has_only_own_lag():
    bars = pd.date_range('2015-01-06',periods=3)
    cube = np.random.default_rng(42).uniform(50,60,(3,17,51))
    x = pd.DataFrame({'date':bars,'ticker':'A'})
    def query(c):
        ix = pd.MultiIndex.from_product([bars[:len(c)],list('ABCDEFGHIJKLMNOPQ')])
        f = pd.DataFrame(m.base.statistics(c).reshape(-1,5),index=ix,columns=m.base.FIELDS)
        return m.base.lag(x,f).iloc[-1]
    ref = query(cube)
    assert ref.ranks_ready==1.
    cube[-1] = 100.
    assert ref.equals(query(cube)) and ref.equals(query(cube[:-1]))
