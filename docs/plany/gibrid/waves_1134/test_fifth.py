"""Maturity, ragged calendars, horizon alignment and signed-boundary solutions."""
import numpy as np
from . import issue,fifth,check_fifth


def test():
    rng=np.random.default_rng(1334)
    def sample(T):
        live=rng.random((T,17))<.8
        live[0]=False
        live[:,3]=False
        live[1:,0]=True
        t=np.arange(T)
        k=.0002*np.exp(rng.normal(0,.35,(10,3,T,17)))
        levels=np.exp(.01*(t[None,:]+np.array([1,5,22])[:,None]))
        k[:,:,:,0]=.0002*levels
        y=k[0]*np.exp(rng.normal(-.15,.7,k.shape[1:]))
        y[:,::3,::4]=np.nan
        y[:,:,3]=0.
        for lag in (4,17,21):
            idx=fifth.positions(live,lag)
            np.testing.assert_array_equal(idx[lag:,0],t[lag:]-lag)
        z,u=fifth.features(k,live)
        np.testing.assert_allclose((z+u)[:30,:,0],0.,atol=1e-13)
        return k,live,y
    past=[sample(53) for _ in range(6)]
    K,live,_=sample(156)
    for hist in [[],past[:1],past]:
        a,c=fifth.combine(K,live,hist)
        b,e=check_fifth.combine(K,live,hist)
        print(len(hist),issue.compare_all(c,e,1e-9),issue.compare(a,b,'REV'))
        for m in (3,19,90):
            for func in (fifth.combine,check_fifth.combine):
                short,w=func(K[:,:,:m],live[:m],hist)
                issue.compare(short,a[:,:,:m],'PREFIX')
                issue.compare_all(c,w,1e-9)
    print('PASS 50 × 3 × 17 revisions with missing sessions and fixed-target identity')


if __name__=='__main__':
    test()
