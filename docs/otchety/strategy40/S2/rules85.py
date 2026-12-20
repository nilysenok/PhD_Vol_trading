"""Path of pressure and amplitude overlap."""
import numpy as np
from book import Rule,shock
import rules84
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def filters(d1,d2,d3,x,s):
    return dict(A=(abs(d1)+abs(d2)<=s/2)&(d3 < -s),
                B=(np.maximum.reduce([d1,d2,d3])<0)&(np.minimum.reduce([d1,d2,d3])>=x/2),
                C=(d1<0)&(d2<d1)&(d3>d2/2),D=np.ones_like(x,bool))


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,3]
    x,s,e=shock(ref,np.where(p.present[:,:,1:4].all(2),c,np.nan))
    d1=np.log(p.close[:,:,1]/ref)
    d2,d3=np.log(p.close[:,:,2:4]/p.close[:,:,1:3]).transpose(2,0,1)
    return {k:Rule(ref,x,s,e,e&z,np.full_like(x,np.inf),c,4,10)
            for k,z in filters(d1,d2,d3,x,s).items()}


def matched(p,r,books):
    return rules84.matched(p,r,dict(books,N=books['D']))
