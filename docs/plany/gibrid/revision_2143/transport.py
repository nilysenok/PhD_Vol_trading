"""Support conditions only. No loss evaluation, fit or saved weights."""
import sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from .contrast import HERE,put
from ..fundamental_2133 import inputs
from ..waves_1634 import bank


def feasible(edges,lower):
    n,m=edges.shape
    scale=100
    a=m*scale-lower*edges.sum(1)
    b=n*scale-lower*edges.sum(0)
    assert a.sum()==b.sum()
    if min(a.min(),b.min())<0:
        return False
    # Graph nodes are source, dates, horizons, sink.
    rows,cols=np.where(edges)
    i=np.r_[np.zeros(n,int),1+rows,n+1+np.arange(m)]
    j=np.r_[1+np.arange(n),n+1+cols,np.full(m,n+m+1)]
    c=np.r_[a,np.full(len(rows),m*scale),b]
    graph=csr_matrix((c,(i,j)),shape=(n+m+2,n+m+2))
    return maximum_flow(graph,0,n+m+1).flow_value==a.sum()


def collect(data):
    for key in data:
        if '2014' in key:
            continue
        _,_,y,v=inputs.training(data,key,0)
        _,_,alt,dates=inputs.training(data,key,1)
        valid=y>0
        assert np.array_equal(alt>0,valid) and np.array_equal(v[valid],dates[valid])
        ns=valid[:,:,0].sum(0)
        for i,n in enumerate(ns):
            t,h=np.where(valid[:,i,:])
            facts,ix=np.unique(v[t,i,h],return_inverse=True)
            assert len(facts)==n
            e=np.zeros((n,22),bool)
            e[ix,h]=True
            assert e.sum()==len(h)
            depth=e.sum(1)
            assert np.array_equal(e,np.arange(22)<depth[:,None])
            j=np.arange(1,22)
            spare=n*j-22*(depth[:,None]<=j).sum(0)
            exact=feasible(e,0)
            assert exact==(spare.min()>=0)
            positive=feasible(e,1) if spare.min()>0 else False
            yield dict(key=key,index=i,n=n,all_equal=int(np.ptp(ns)==0),smallest=ns.min(),
                       largest=ns.max(),uniform_within=int(exact),slack=spare.min()/(22*n),
                       tightest=j[spare.argmin()],positive_certificate=int(positive))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    assert feasible(np.eye(2,dtype=bool),0) and not feasible(np.array([[1,0],[1,0]],bool),0)
    result=pd.DataFrame(collect(inputs.build()[1]))
    assert len(result)==306
    put('transport',result,bool(sys.argv[1:]))
    print(result[['all_equal','uniform_within','positive_certificate','slack']].agg(['min','max','sum']))
