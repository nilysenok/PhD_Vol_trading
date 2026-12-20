"""One-sided, collinear, inactive and general sources."""
import numpy as np
from . import issue,seventh,check_seventh


def test():
    rng=np.random.default_rng(1434)
    def sample(T):
        K=.0002*np.exp(rng.normal(0,.35,(T,17)))
        V=K*np.exp(rng.normal(0,.3,(25,T,17)))
        V[0]=K
        V[1]=K*2.
        V[2]=K*.5
        y=K*np.exp(rng.normal(-.05,.75,K.shape))
        y[::3,::2]=np.nan
        y[1::4,1::2]=0
        return K,V,y
    hist=[sample(53) for _ in range(12)]
    K,V,_=sample(132)
    for records in [[],hist[:1],hist]:
        a,c=seventh.combine(K,V,records)
        b,e=check_seventh.combine(K,V,records)
        print(len(records),issue.compare_all(c,e,1e-9),issue.compare(a,b,'EXTEND'))
        assert c[0,0]==c[25,0]==c[25,1]==c[26,1]==c[27,0]==0.
        for func in (seventh.combine,check_seventh.combine):
            short,w=func(K[:37],V[:,:37],records)
            issue.compare(short,a[:,:37],'PREFIX')
            issue.compare_all(c,w,1e-9)
    for y,act in [(K*3,(1.,0.)),(K*.2,(0.,1.))]:
        for func in (seventh.combine,check_seventh.combine):
            _,w=func(K,V,[(K,V,y)])
            np.testing.assert_allclose(w[1:3,0],act,atol=1e-12)
    print('PASS 50 extensions including both exact endpoints')


if __name__=='__main__':
    test()
