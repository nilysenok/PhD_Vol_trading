from decimal import localcontext,Decimal as D
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue749b as hp,queue749 as r


def test_source():
    gen=np.random.default_rng(42)
    x=gen.uniform(.1,.5,(25,17))
    y=gen.uniform(.1,.5,(25,17))
    with localcontext() as ctx:
        ctx.prec=52
        a=list(hp.designs(x,y))
        z=(x-y)/(x+y)
        u,w,n=r.c.state(z)
        for t,b,c in zip(a,u,w):
            np.testing.assert_allclose(hp.decimal(t).astype(float),r.features(z,b,c),atol=1.e-14)
        empty=list(hp.designs(x,x))
        for t in empty:
            assert not t[:,:,34:].any()


def test_frozen():
    gen=np.random.default_rng(123)
    x=gen.uniform(.1,.5,(35,17))
    y=gen.uniform(.1,.5,(35,17))
    t=gen.uniform(.1,.3,(35,17))
    def run(x,y,t):
        old=hp.Moments()
        s=np.arange(30)
        v=np.tile((s+1)[:,None],(1,17))
        a=list(hp.designs(x[:31],y[:31]))[1]
        m=t[:30]>0
        old.append(a[:30],s,v,m,30,x[:30],t[:30])
        with pytest.raises(ValueError):
            old.prepare(30)
        info=old.prepare(31)
        assert info[1]
        base,hpcount,b,p=old.issue(a[30:],info,True,x[30:31])
        np.testing.assert_allclose((b**2).sum(2),np.tile((b[0]**2).sum(1),(4,1)),atol=1.e-15)
        assert abs(b).max()<=.5
        gamma,norm,sig=info[2]
        mat=hp.decimal(a[:30][m])
        f=mat[:,34:]-mat[:,:34]@gamma
        assert abs(f.T@f/17-norm).max()<D('1e-35')
        return p
    with localcontext() as ctx:
        ctx.prec=52
        ref=run(x,y,t)
        x[31:]=10
        t[30:]=10
        np.testing.assert_array_equal(run(x,y,t),ref)
        np.testing.assert_array_equal(run(x[:31],y[:31],t[:30]),ref)


def test_rank():
    with localcontext() as ctx:
        ctx.prec=52
        a=hp.Moments()
        a.days=23
        with pytest.raises(ValueError):
            a.prepare(50)
        assert all(12252240%i==0 for i in range(1,18))
        assert not abs(D('1e-12')-D('1.0001e-12'))>D('1e-11')
        assert abs(D('1e-12')-D('1.0001e-12'))>D('1e-11')*D('1e-12')
