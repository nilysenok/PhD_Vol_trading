"""К621. Personal clocks for delayed feedback in a two-expert log pool."""
from collections import deque
import numpy as np
from .joint614 import BREAK

CHANNELS = 'ORH'
WEIGHTS = ('G',)+tuple(k+j for k in CHANNELS for j in 'RKC')
RULES = ('B','XP','T','P')+WEIGHTS


def proportion(a):
    x = np.maximum(0.,a)
    d = x.sum(axis=-1)
    return np.divide(x[...,1],d,out=np.full_like(d,.5,dtype=float),where=d>0.)


def weights(score,n):
    personal,reflected,hier,common = score
    mass = n.sum()-n
    peers = hier.sum(axis=0)-hier
    prior = np.divide(peers,mass[:,None],out=np.zeros_like(hier),where=mass[:,None]>0.)
    h = np.where(n[:,None]>0.,hier+np.sqrt(n[:,None])*prior,peers)
    return np.stack((proportion(personal),proportion(reflected),proportion(h),
                     np.full(len(n),proportion(common.sum(axis=0)))))


def gradient(y,old_f,b,p):
    d = (y/old_f-1.)*b
    return np.stack((-p*d,(1.-p)*d),axis=-1)


class Clock:
    def __init__(self,names,h):
        self.names = names
        self.h = h
        self.q = [deque() for _ in names]
        self.n = np.zeros(len(names),int)
        self.last = np.full(len(names),np.datetime64('NaT','D'))
        self.a = np.zeros((4,len(names),2))
        self.start = None
        self.issued = None

    def close(self,t,y):
        day,b,w,f = self.issued
        if t!=day or np.isinf(y).any() or (y<0.).any():
            raise ValueError('close')
        active,records = [],[]
        for i in np.flatnonzero(~np.isnan(y)):
            q = self.q[i]
            q.append((day,b[i],w[:,i],f[:,i]))
            if len(q)<=self.h:
                continue
            j,spread,pred,forecast = q.popleft()
            if j>=t:
                raise ValueError('maturity')
            if t==BREAK and self.names[i]=='IRAO':
                continue
            active.append(i)
            records.append((spread,pred,forecast))
        if active:
            b,p,f = [np.stack(column,axis=-1) for column in zip(*records)]
            self.a[:,active] += gradient(y[active],f,b,p)
            self.a[1,active] = np.maximum(0.,self.a[1,active])
            self.n[active] += 1
            self.last[active] = t
        self.issued = None
        if not np.isfinite(self.a).all():
            raise ValueError('score')

    def open(self,t,xp,direct,reset):
        if self.issued is not None or (self.last>=t).any():
            raise ValueError('order')
        w = weights(self.a,self.n)
        if reset:
            self.start = w.copy()
        p = [w[3]]
        for k in range(3):
            p.extend((w[k],self.start[k],np.roll(w[k],-1)))
        b = np.log(direct/xp)
        self.issued = t,b,w,xp*np.exp(w*b)
        return np.stack(p,axis=1)


def issue(names,h,times,starts,rv,xp,direct):
    # rv is a physically truncated table at replay, never consulted at t.
    state = Clock(names,h)
    trail,counts,last = [],[],[]
    for k,t in enumerate(times):
        if k:
            state.close(times[k-1],rv[k-1])
        trail.append(state.open(t,xp[k],direct[k],starts[k]))
        counts.append(state.n.copy())
        last.append(state.last.copy())
    w = np.stack(trail)
    if not ((w>=0.)&(w<=1.)).all():
        raise ValueError('weight')
    return w,np.stack(counts),np.stack(last)


def history(names,h,dates,blocks,rv,xp,direct):
    starts = np.r_[True,blocks[1:]!=blocks[:-1]]
    ends = np.r_[starts[1:],True]
    w,n,v = issue(names,h,dates,starts,rv,xp,direct)
    for k in np.flatnonzero(starts|ends):
        span = slice(0,k+1)
        # Rebuild from historical observations only. Optimised by taking the
        # prefix of the verified expert streams, not a rescaling of the panel.
        short = issue(names,h,dates[span],starts[span],rv[:k],xp[span],direct[span])
        for a,b in zip(short,(w,n,v)):
            np.testing.assert_array_equal(a[-1],b[k])
    return w,n,v


def combine(base,w):
    a = base['XP']
    b = np.log(base['T']/a)
    out = dict(**base,P=a*np.exp(.5*b))
    out.update({k:a*np.exp(w[:,:,j]*b) for j,k in enumerate(WEIGHTS)})
    if tuple(out)!=RULES or any(not (np.isfinite(x)&(x>0.)).all() for x in out.values()):
        raise ValueError('forecast')
    return out
