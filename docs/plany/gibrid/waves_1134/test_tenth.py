"""Two exact nested cases, zero log-sum, missing targets and time cuts."""
import numpy as np
from . import issue,tenth,check_tenth,ninth


def test():
    rng=np.random.default_rng(1584)
    K=np.exp(rng.normal(-8,.45,(92,17)))
    V=K*np.exp(rng.normal(0,.27,(25,92,17)))
    y=K*np.exp(rng.normal(.1,.65,K.shape))
    y[::3,::2]=np.nan
    y[1::4,1::2]=0
    y[:,2]=0
    V[2]=K
    for hist in [[],[(K,V,y)],[(K,V,y)]*5]:
        a,c=tenth.combine(K,V,hist)
        b,d=check_tenth.combine(K,V,hist)
        print(len(hist),issue.compare_all(c,d,1e-9),issue.compare(a,b,'INTERCEPT'))
        assert abs(c[25:,1:].sum(axis=1)).max()<1e-10
        assert (c[[13,14,38,39],0]==1.).all()
        zeros=np.zeros((50,*K.shape))
        prev,coef=ninth.combine(K,V,zeros,[(k,v,zeros,target) for k,v,target in hist])
        j=np.delete(np.arange(25),[13,14])
        issue.compare(a[j],prev[j],'NESTED')
        for func in [tenth.combine,check_tenth.combine]:
            out,e=func(K[:15],V[:,:15],hist)
            issue.compare_all(c,e,1e-9)
            issue.compare(a[:,:15],out,'PREFIX')
    V[:]=K
    y=K*2.
    for func in [tenth.combine,check_tenth.combine]:
        a,c=func(K,V,[(K,V,y)])
        issue.compare(a[25:],V,'CENTER')
        issue.compare(a[:25],V*((22.+2*len(K))/(22.+len(K))),'SHIFT')
    print('PASS 50 level ablations and exact common scale')


if __name__=='__main__':
    test()
