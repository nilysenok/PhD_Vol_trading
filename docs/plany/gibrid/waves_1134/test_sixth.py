"""Calendar projection and sensitivity to missing signals."""
import numpy as np
from . import issue,sixth,check_sixth


def test():
    rng=np.random.default_rng(1403)
    def sample(T):
        C=rng.normal(0,.15,(5,T,17))
        C[:,:,4]=np.nan
        C[:,::4]=np.nan
        C[2,::2,7]=np.nan
        K=.0002*np.exp(rng.normal(0,.4,(10,3,T,17)))
        y=K[0]*np.exp(rng.normal(-.15,.7,K.shape[1:]))
        y[:,::3,::4]=np.nan
        y[:,::5,1]=0.
        return K,C,y
    hist=[sample(53) for _ in range(6)]
    K,C,_=sample(132)
    series=(np.arange(0,264,2),C,C)
    days=np.arange(1,265,2)
    for d in (days,days+1):
        a,b,old=sixth.past(series,d)
        np.testing.assert_array_equal(old,days-1)
        np.testing.assert_array_equal(a,C)
    for records in [[],hist[:1],hist]:
        a,c=sixth.combine(K,C,records)
        b,e=check_sixth.combine(K,C,records)
        print(len(records),issue.compare_all(c,e,1e-9),issue.compare(a,b,'SYNC'))
        issue.compare(a[:,:,:,4],np.tile(K[:,:,:,4],(5,1,1)),'MISSING')
        for func in (sixth.combine,check_sixth.combine):
            short,w=func(K[:,:,:37],C[:,:37],records)
            issue.compare(short,a[:,:,:37],'PREFIX')
            issue.compare_all(c,w,1e-9)
    print('PASS 50 × 3 × 17 signed intraday signals')


if __name__=='__main__':
    test()
