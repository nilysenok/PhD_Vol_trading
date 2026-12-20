"""Algebraic checks at nonzero, homogeneous, absent and single-source dispersion."""
import numpy as np
from . import issue,seventh,eighth,check_eighth


def test():
    rng=np.random.default_rng(1484)
    K=np.exp(rng.normal(-8,.45,(51,17)))
    V=K*np.exp(rng.normal(0,.27,(25,51,17)))
    y=K*np.exp(rng.normal(.1,.65,K.shape))
    y[::3,::2]=np.nan
    y[1::4,1::2]=0
    z,u=eighth.design(K,V)
    close=issue.compare_all
    close(u,check_eighth._design(K,V)[1])
    close(u,np.roll(eighth.design(1./K,1./V)[1],25,axis=0))
    close(u,eighth.design(K*1000,V*1000)[1])
    elevated=V.copy()
    elevated[11]*=12
    close(u[[11,36]],eighth.design(K,elevated)[1][[11,36]])
    for hist in [[],[(K,V,y)],[(K,V,y)]*5]:
        a,c=eighth.combine(K,V,hist)
        b,d=check_eighth.combine(K,V,hist)
        print(len(hist),close(c,d,1e-9),issue.compare(a,b,'DISAGREE'))
    same=np.repeat(V[:1],25,axis=0)
    hist=[(K,same,y)]
    plain,w=seventh.combine(K,same,hist)
    close(eighth.design(K,same)[1],np.zeros_like(u))
    for func in [eighth.combine,check_eighth.combine]:
        a,c=func(K,same,hist)
        close(c,np.tile(w[:25],(2,1)),1e-9)
        issue.compare(a,np.tile(plain[:25],(2,1,1)),'NESTED')
    print('PASS 50 leave-one-out pairs and inversion')


if __name__=='__main__':
    test()
