import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue684 as g,screen684 as run
from models_v2.gl3v.gibrid.queue681 import matrix


def fake():
    rng=np.random.default_rng(38)
    days=pd.bdate_range('2014-06-02','2016-12-31')
    names=['IRAO']+[f'T{i:02}' for i in range(16)]
    return pd.DataFrame(dict(ticker=np.repeat(names,len(days)),date=list(days)*17,
                             rv=np.exp(rng.normal(size=len(days)*17))/1.e4))


def test_direct():
    rng=np.random.default_rng(26)
    x=rng.normal(size=(8,17,6))
    y=rng.normal(size=(8,17))
    y[0,2]=1000.
    x[1,2]=0.
    y[1,2]=0.
    info={}
    params=g.setup(x,y,info)
    S,V,A,B=g.impact(x,y,params,info)
    for t in range(8):
        clipped=x.copy()
        clipped[t]=0.
        complete=g.setup(clipped,y,{})
        np.testing.assert_allclose(complete[-1],A[t],atol=1.e-10)
        for i in range(17):
            partial=clipped.copy()
            partial[t,i]=x[t,i]
            np.testing.assert_allclose(g.setup(partial,y,{})[-1][i],V[t,i],atol=1.e-10)
            take=np.arange(8)!=t
            a=x[take,i]
            K=a.T@a+22.*np.eye(6)
            direct=np.linalg.solve(K,a.T@y[take,i]+22.*params[3])
            np.testing.assert_allclose(direct,S[t,i],atol=1.e-10)
            local=x[:,i]
            ref=np.linalg.solve(local.T@local+22.*np.eye(6),local.T@y[:,i]+22.*complete[3])
            np.testing.assert_allclose(ref,B[t,i],atol=1.e-10)


def test_sign():
    assert g.flip(0.,-1.,1.)==-1
    assert g.flip(2.,0.,1.)==g.flip(-2.,-3.,0.)==1
    assert g.flip(2.,.1,1.)==g.flip(-2.,-3.,-.1)==0
    x=np.zeros((4,17,6))
    y=np.ones((4,17))
    assert not g.impact(x,y,g.setup(x,y,{}),{})[2].any()


def test_full():
    data=fake()
    axis,names,q,has=matrix(data)
    panel=data.loc[~((data.ticker=='T05')&data.date.isin(pd.to_datetime(axis[[45,72,93]])))]
    graph,studies=run.build(2016,'full',panel)
    assert len(graph)==255
    assert [len(g.summary(*args)[0]) for args in studies]==[51]*15
    alt=panel.copy()
    alt.loc[alt.date>='2016-01-01','rv']=91.
    assert run.build(2016,'full',alt)[0]==graph
    with pytest.raises(ValueError):
        run.precheck(pd.DataFrame(graph),pd.DataFrame(graph))


def test_calendar():
    axis,names,q,has=matrix(fake())
    result=g.design(q,has,22)
    assert all((days<len(q)).all() for days,*_ in result)
    with pytest.raises(ValueError):
        g.design(np.ones_like(q),has,1)
    with pytest.raises(ValueError):
        g.pack(result[:16])
