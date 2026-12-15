from itertools import combinations,product
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue742 as g


def test_bits():
    for m in range(2,10):
        b=np.array(list(product([0,1],repeat=m)))
        x=g.contrasts(b)
        b[:,[-2,-1]]=b[:,[-1,-2]]
        y=g.contrasts(b)
        for k in ('A','C'):
            np.testing.assert_allclose(x[k],y[k])
        np.testing.assert_allclose(x['P'],-y['P'])


def test_age():
    groups=[]
    for m in range(2,10):
        for k in range(2,m+1):
            terms=[]
            for pos in combinations(range(1,m),k-1):
                terms.append([22,22,5,1,1,k,m,0,0,sum(y-x for x,y in combinations(pos+(m,),2))])
            groups.append(abs(g.features(np.array(terms))['W'].mean()))
    assert max(groups)<1.e-14


def example():
    return pd.DataFrame(dict(date=pd.date_range('2014-10-01',periods=160),rv=np.full(160,1.e-6)))


def test_maturity():
    a=example()
    s=a.date.to_numpy('datetime64[D]')
    old=g.observe(a,s,True)
    assert (old[:44]==-1).all() and (old[44:,0]==-1).sum()==44
    for j in (20,44,74,114,159):
        new=a.copy()
        new.loc[j:,'rv']=0
        for f in [new,a.iloc[:j]]:
            np.testing.assert_array_equal(g.observe(f,s[[j]],True),old[[j]])


def test_zero_and_threshold():
    a=example()
    a.loc[22:25,'rv']=2.e-6
    a.loc[26:27,'rv']=3.e-6
    a.loc[42:43,'rv']=0.
    z=g.observe(a,a.date.to_numpy('datetime64[D]')[[44]],False)
    assert z[0,5:].tolist()==[2,6,1,0,1]
    assert g.features(z)['D'][0]==0


def test_paths():
    names=['IRAO']+list('ABCDEFGHIJKLMNOP')
    s=example().date.to_numpy('datetime64[D]')
    a=pd.concat([example().assign(ticker=name) for name in names],ignore_index=True)
    a=a[~((a.ticker=='A')&(a.date=='2014-12-17'))]
    raw=np.stack([g.observe(a[a.ticker==n],s,n=='IRAO') for n in names],axis=1)
    masks,packet=g.paths(a,names,s,22,raw)
    assert masks['paths'].sum(0).tolist()==[138,137]+[138]*15
    assert masks['broken'][:,0].sum()==23
    assert masks['valid'].sum()+masks['missing'].sum()+masks['broken'].sum()==masks['paths'].sum()
    assert len(list(g.moments(names,s,packet,22,False)))==6


def test_moment():
    s=np.array([0,0,1])
    y=g.contrasts(np.array([[0,1],[1,1],[1,0]]))
    z=g.summarize(s,s+3,np.array([0,1,0]),np.array([0.,0.,1.]),y,s>=0,1)
    assert z['covL']==-.25 and z['flipL']==0 and z['discord']==2
