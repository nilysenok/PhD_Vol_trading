"""Projected KKT and nested controls on simulated panels."""
import numpy as np
from . import issue,ninth,check_ninth


def test():
    rng=np.random.default_rng(1534)
    K=np.exp(rng.normal(-8,.45,(149,17)))
    V=K*np.exp(rng.normal(0,.27,(25,149,17)))
    U=rng.normal(.03,.07,(50,149,17))
    y=K*np.exp(rng.normal(.1,.65,K.shape))
    y[::3,::2]=np.nan
    y[1::4,1::2]=0
    y[:,2]=0
    V[2]=K
    U[1]=0
    for hist in [[],[(K,V,U,y)],[(K,V,U,y)]*5]:
        a,c=ninth.combine(K,V,U,hist)
        b,d=check_ninth.combine(K,V,U,hist)
        print(len(hist),issue.compare_all(c,d,1e-9),issue.compare(a,b,'PERSONAL'))
        assert (c[:,4]==0.).all() and c[2,0]==c[1,1]==0.
        for func in [ninth.combine,check_ninth.combine]:
            out,e=func(K[:15],V[:,:15],U[:,:15],hist)
            issue.compare_all(c,e,1e-9)
            issue.compare(a[:,:15],out,'PREFIX')
            k,v,t=K.copy(),V.copy(),U.copy()
            k[15:]*=2.1
            v[:,15:]*=.42
            t[:,15:]*=-.17
            issue.compare(a[:,:15],func(k,v,t,hist)[0][:,:15],'FUTURE')
    V[:]=K
    U[:]=0.
    m=(22+np.where(y>0,y/K,0.).sum(axis=0))/(22+(y>0).sum(axis=0))
    for func in [ninth.combine,check_ninth.combine]:
        a,c=func(K,V,U,[(K,V,U,y)])
        issue.compare(a,np.tile(K*m,(50,1,1)),'ANALYTIC')
        assert (c[:,:2]==0.).all()
    print('PASS 50 personal levels, no history and zero regressors')


if __name__=='__main__':
    test()
