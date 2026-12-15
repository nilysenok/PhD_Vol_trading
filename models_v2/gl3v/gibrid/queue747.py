"""K750. Availability and geometry on the complete panel of prior queries."""
import numpy as np
from .queue746 import trainmask

I,J=np.triu_indices(17,1)
A=np.eye(17)[I]-np.eye(17)[J]
Q=np.zeros((17,16))
for k in range(1,17):
    Q[:k,k-1]=1.
    Q[k,k-1]=-k
    Q[:,k-1]/=np.sqrt(k*(k+1))
D=np.einsum('ij,jk->ik',A,Q)
REST=np.array([np.flatnonzero(row==0.) for row in A])
MARKS='MVH'


def mask(names,s,y,v,end):
    ok=trainmask(names,y,v)
    if np.any((v[ok]>end)|(v[ok]<=np.broadcast_to(s[:,None],v.shape)[ok])):
        raise ValueError('calendar')
    both=ok[:,I]&ok[:,J]
    same=both&(v[:,I]==v[:,J])
    return both,same,v[:,I]


def state(x):
    if not np.all(np.isfinite(x)&(abs(x)<=1)):
        raise ValueError('invalid')
    a=x[:,REST]
    den=(a*a).sum(2)
    num=(a**4).sum(2)
    H=np.divide(num,den**2,out=np.zeros_like(num),where=den>0)
    full=(x*x).sum(1)
    h=np.divide((x**4).sum(1),full**2,out=np.zeros_like(full),where=full>0)
    res=np.stack([a.mean(2),a.var(2),H])
    wide=np.stack([x.mean(1),x.var(1),h])
    def minus(t):
        return t.sum(1,keepdims=True)-t[:,I]-t[:,J]
    np.testing.assert_allclose(minus(x)/15,res[0],rtol=0,atol=2.e-14)
    np.testing.assert_allclose(minus(x*x)/15-res[0]**2,res[1],rtol=0,atol=2.e-14)
    ok=den>1.e-3
    np.testing.assert_allclose(minus(x**4)[ok]/minus(x*x)[ok]**2,H[ok],rtol=1.e-9,atol=1.e-9)
    one=x[:,np.where(~np.eye(17,dtype=bool))[1].reshape(17,16)]
    dev=x-x.mean(1,keepdims=True)
    def center(v):
        return v-v.mean(1,keepdims=True)
    np.testing.assert_allclose(center(one.mean(2)),-dev/16,atol=2.e-14,rtol=0)
    np.testing.assert_allclose(center(one.var(2)),-17*center(dev**2)/256,atol=2.e-14,rtol=0)
    return res,wide,int((den==0).sum())


def project(raw):
    node=np.einsum('ij,tik->tjk',A,raw)/17
    return node,np.einsum('ij,tjk->tik',A,node)


def span(mat):
    val,b=np.linalg.eigh(mat)
    keep=val>1.e-10*max(1.,val.max())
    return val[keep],b[:,keep]


def ranks(gram):
    def rank(x):
        return len(span(x)[0])
    subset=np.r_[:18,34:50]
    return (rank(gram[:18,:18]),rank(gram[:34,:34]),
            rank(gram[np.ix_(subset,subset)]),rank(gram))


def energy(raw,proj):
    def gram(x):
        a=x.reshape(-1,16)
        return np.einsum('ij,ik->jk',a,a)
    r=gram(raw)
    val,b=span(r)
    lo=hi=0.
    if len(val):
        basis=b/np.sqrt(val)
        ratios=np.linalg.eigvalsh(np.einsum('ij,ik,kl->jl',basis,gram(proj),basis))
        lo,hi=ratios.min(),ratios.max()
        assert lo>=-1.e-10 and hi<=1+1.e-10
    total=np.trace(r)
    cost=((raw-proj)**2).sum()
    return dict(energy=total,residual=cost,ratio=cost/total if total else 0.,lower=lo,upper=hi)


def gram(x,wide,raw,same):
    idx,edge=np.nonzero(same)
    own=np.stack([x[idx,I[edge]],x[idx,J[edge]]],axis=1)
    design=np.column_stack([D[edge],own[:,0]-own[:,1],own[:,0]**2-own[:,1]**2,
                            D[edge]*wide[idx,None],raw[idx,edge]])
    design/=np.sqrt(same.sum(1)[idx,None])
    return np.einsum('ij,ik->jk',design,design)


class History:
    def __init__(self):
        self.both=np.zeros(136,int)
        self.same=np.zeros(136,int)
        self.dates=[set() for _ in I]
        self.days=self.full=0
        self.grams=np.zeros((3,2,50,50))
        self.end=None

    def append(self,s,both,same,v,x,signals,wide,end):
        if self.end is not None and self.end>=s.min():
            raise ValueError('overlap')
        self.end=end
        self.days+=same.any(1).sum()
        self.full+=same.all(1).sum()
        self.both+=both.sum(0)
        self.same+=same.sum(0)
        for k,b in enumerate(self.dates):
            b.update(v[same[:,k],k])
        for j,z in enumerate(signals):
            raw=z[:,:,None]*D
            for k,design in enumerate([raw,project(raw)[1]]):
                self.grams[j,k]+=gram(x,wide[j],design,same)

    def report(self,cut,names,key,signals,zero,out):
        if self.end is not None and self.end>=cut:
            raise ValueError('immature')
        dates=np.array(list(map(len,self.dates)))
        for k,(i,j) in enumerate(zip(I,J)):
            out['pairs'].append(dict(**key,i=names[i],j=names[j],both=self.both[k],same=self.same[k],
                                     dates=dates[k],last=str(max(self.dates[k])) if dates[k] else ''))
        active=(self.same>=22)&(dates>=22)
        counts=abs(A).T.astype(int) @ active.astype(int)
        for k,name in enumerate(names):
            n=self.same[A[:,k]!=0]
            out['names'].append(dict(**key,ticker=name,partners=counts[k],minimum=n.min(),maximum=n.max()))
        for j,z in enumerate(signals):
            a,b,c,d=ranks(self.grams[j,0])
            aa,bb,e,f=ranks(self.grams[j,1])
            assert (a,b)==(aa,bb)
            raw=z[:,:,None]*D
            geom=energy(raw,project(raw)[1])
            weak=counts.min()>=1 and self.days>=22 and e-a==16
            strong=weak and self.same.min()>=44 and dates.min()>=44 and f-b==16
            out['geometry'].append(dict(**key,signal=MARKS[j],days=self.days,full=self.full,
                both=self.both.sum(),same=self.same.sum(),lost=(self.both-self.same).sum(),
                minimum=self.same.min(),minimum_v=dates.min(),rank18=a,rank34=b,raw34=c,
                raw50=d,proj34=e,proj50=f,zero=zero,**geom,weak=int(weak),strong=int(strong)))
