"""K751. One Newton step on mature pairs, then score actual terminal levels."""
import numpy as np
from . import queue747 as c

I,J=c.I,c.J
PENALTY=22/17


def cap(a):
    return a/max(1.,8*abs(a).max())


def projected(z,wide):
    return c.project((z-wide[:,None])[:,:,None]*c.D)


def step(gram,left):
    val=np.linalg.solve(gram+PENALTY*np.eye(len(left)),left)
    beta=cap(np.einsum('ij,j->i',c.Q,val[:16]))
    scalar=np.clip(val[16:],-.125,.125)
    coef=np.r_[np.einsum('ij,i->j',c.Q,beta),scalar]
    return coef,beta,scalar


def derivatives(same,y,base):
    day,j=np.nonzero(same)
    r=y[day,I[j]]/base[day,I[j]]
    t=y[day,J[j]]/base[day,J[j]]
    assert np.all((r>0)&(t>0))
    n=same.sum(1)[day]
    return day,j,(r-t)/2/n,(r+t)/4/n


class Fit:
    def __init__(self):
        self.gram=np.zeros((3,50,50))
        self.left=np.zeros((3,50))
        self.cut=None

    def append(self,end,s,v,same,x,a,wide,y,xp):
        day,j,l,k=derivatives(same,y,xp)
        if self.cut is not None and self.cut>=s.min():
            raise ValueError('overlap')
        if not ((s[day]<v[day,j])&(v[day,j]<=end)).all():
            raise ValueError('maturity')
        self.cut=end
        one=x[day,I[j]]
        two=x[day,J[j]]
        core=np.column_stack([c.D[j],one-two,one*one-two*two])
        for h,(z,w) in enumerate(zip(a,wide)):
            extra=projected(z,w)[1]
            design=np.column_stack([core,w[day,None]*c.D[j],extra[day,j]])
            self.gram[h]+=np.einsum('ij,ik->jk',design,design*k[:,None])
            self.left[h]+=np.einsum('ij,i->j',design,l)

    def coefficients(self,cut,ready):
        if self.cut is not None and self.cut>=cut:
            raise ValueError('feedback')
        m,g=(self.gram,self.left) if ready else (self.gram*0,self.left*0)
        a,b,scalar=step(m[0,:18,:18],g[0,:18])
        yield 'C',b,*scalar
        for j,key in enumerate(c.MARKS):
            matrix=m[j]
            prev=a
            for k,letter in [(18,'Z'),(34,'I')]:
                section=slice(k,k+16)
                rest=g[j,section]-np.einsum('ij,j->i',matrix[section,:k],prev)
                z,t,_=step(matrix[section,section],rest)
                yield key+letter,t,0.,0.
                prev=np.r_[prev,z]


def positions(x,a,wide,params):
    b,u,v=params['C']
    t=b+x*u+x*x*v
    parent=t-t.mean(1,keepdims=True)
    actions={'C':parent}
    for l,z,w in zip(c.MARKS,a,wide):
        market=parent+w[:,None]*params[l+'Z'][0]
        actions[l+'Z']=market
        beta=params[l+'I'][0]
        for j,value in [('I',beta),('S',np.roll(beta,1)),('O',-beta)]:
            edge=(z-w[:,None])*(value[I]-value[J])
            add=np.einsum('ij,ti->tj',c.A,edge)/17
            actions[l+j]=market+add
    for v in actions.values():
        assert np.isfinite(v).all() and abs(v.sum(1)).max()<1.e-12
    return actions


def effects(y,v,prices,actions):
    valid=y>0
    weights=1./(valid.shape[1]*valid.sum(0))[np.nonzero(valid)[1]]
    dates,index=np.unique(v[valid],return_inverse=True)
    for letter,t in actions.items():
        parents=['XP'] if letter=='C' else ['C'] if letter.endswith('Z') else [letter[0]+'Z']
        if letter.endswith('I'):
            parents.append('XP')
        for parent in parents:
            step=t-actions.get(parent,0.)
            b=step[valid]
            r=y[valid]/prices[parent][valid]
            linear=weights*(r-1)*b
            cost=weights*r*(np.expm1(-b)+b)
            gain=linear-cost
            parts=np.bincount(index,weights=gain)
            delta=gain.sum()
            flips=int((np.sign(delta)*(delta-parts)<-1.e-12).sum()) if abs(delta)>1.e-12 else 0
            yield dict(rule=letter,parent=parent,linear=linear.sum(),cost=cost.sum(),gain=delta,
                       square=(step**2).mean(),dates=len(dates),win=(parts>1.e-12).sum(),flips=flips)


def paired(same,y,prices,actions):
    n=same.any(1).sum()
    for channel in c.MARKS:
        d=actions[channel+'I']-actions[channel+'Z']
        day,j,l,k=derivatives(same,y,prices[channel+'Z'])
        value=d[day,I[j]]-d[day,J[j]]
        yield dict(signal=channel,days=n,linear=np.sum(l*value)/max(1,n),
                   cost=.5*np.sum(k*value**2)/max(1,n))
