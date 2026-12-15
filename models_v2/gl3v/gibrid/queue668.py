"""K671: marked renewals over personal session time."""
from functools import lru_cache
import numpy as np
from . import queue664 as episode
from .screen591 import source
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)

H=np.array([2,6,23])


def survival(n,h):
    return ((n+21.)*(n+22.))/((n+21.+h)*(n+22.+h))


def log_density(n,total,z):
    return np.log(2.+n)-np.log1p(total)-(3.+n)*np.log1p(z/(1.+total))


def joined(m):
    return np.stack((m[0]*m[1]-.25,m[0]*m[6]-.5,m[4]*m[5]-m[2]*m[3]))


def covariance_control(t,m):
    """t: channel x age. m: seven means by age."""
    total=t.sum(axis=1)
    def term(c,i,j):
        return (t[c]*m[i]).sum()*(t[c]*m[j]).sum()/total[c]
    return np.array([term(0,0,1)-.25*total[0],term(1,0,6)-.5*total[1],
                     term(2,4,5)-term(2,2,3)])


class Filter:
    # First 3 posterior laws: joint; next 3 geometric; last 7 single.
    def __init__(self):
        self.logw=None
        self.n=np.zeros((7,0),int)
        self.k=np.zeros((7,0))

    def step(self,obs):
        obs=np.asarray(obs)
        size=self.n.shape[1]
        age=np.arange(size+1,0,-1)
        if size:
            hazard=np.broadcast_to(2./(age[:-1]+22.),(13,size)).copy()
            hazard[3:6]=1./23
            reset=np.logaddexp.reduce(self.logw+np.log(hazard),axis=1,keepdims=True)
            lw=np.concatenate([self.logw+np.log1p(-hazard),reset],axis=1)
        else:
            lw=np.zeros((13,1))
        self.n=np.concatenate((self.n,np.zeros((7,1),int)),axis=1)
        self.k=np.concatenate((self.k,np.zeros((7,1))),axis=1)
        valid=obs>=0
        if (not np.isin(obs[:6],[-1,0,1]).all() or not np.isfinite(obs).all()
            or valid[2]+int(valid[4])>1 or valid[1]!=(obs[0]==1)
            or valid[1]!=valid[6] or (valid[6] and obs[6]<=0)
            or valid[3]!=(obs[2]==1) or valid[5]!=(obs[4]==1)):
            raise ValueError('invalid observations')
        numer=np.where(obs[:6,None]==1,self.k[:6]+1,self.n[:6]-self.k[:6]+1)
        ll=np.zeros_like(self.k)
        ll[:6]=np.where(valid[:6,None],np.log(numer/(self.n[:6]+2.)),0.)
        ll[6]=log_density(self.n[6],self.k[6],obs[6]) if valid[6] else 0.
        joint=np.stack([ll[0]+ll[1],ll[0]+ll[6],ll[2:6].sum(axis=0)])
        lw+=np.concatenate([joint,joint,ll])
        top=lw.max(axis=1,keepdims=True)
        a=np.exp(lw-top)
        self.logw=(lw-top)-np.log(a.sum(axis=1,keepdims=True))
        w=np.exp(self.logw)
        if not (w>0.).all() or not (abs(w.sum(axis=1)-1.)<1.e-12).all():
            raise ValueError('weights')
        self.n+=valid[:,None]
        self.k+=np.maximum(0.,obs[:,None])
        m=(1.+self.k)/(2.+self.n)
        m[6]=(1.+self.k[6])/(1.+self.n[6])
        baseline=np.array([.5]*6+[1.])
        delta=joined(m)
        R,L,C=[],[],[]
        for stay in survival(age,H[:,None]):
            t=w[:3]*stay
            R.append((t*delta).sum(axis=1))
            L.append(joined(baseline+(w[6:]*stay*(m-baseline[:,None])).sum(axis=1)))
            C.append(covariance_control(t,m))
        E=(w[:3]*delta).sum(axis=1)
        U=((22./23.)**H)[:,None]*(w[3:6]*delta).sum(axis=1)
        return np.stack((R,L,np.broadcast_to(E,(3,3)),np.broadcast_to(delta[:,0],(3,3)),U,C),axis=2)


def signals(frame,axis,names):
    I=episode.indicators(frame,axis,names)
    k=(I==1).sum(axis=1,keepdims=True)-(I==1)
    u=(I<0).sum(axis=1,keepdims=True)-(I<0)
    B=np.where(k>=8,1,np.where(k+u<8,0,-1))
    state=np.where((I>=0)&(B>=0),2*B+I,-1)
    obs=np.full((*I.shape,7),-1.,float)
    exists=np.zeros_like(I,bool)
    obs[:,:,0]=I
    obs[:,:,2]=np.where(B==0,I,-1)
    obs[:,:,4]=np.where(B==1,I,-1)
    for i,name in enumerate(names):
        rows=frame.loc[frame.ticker==name]
        pos=axis.searchsorted(rows.date.to_numpy('datetime64[D]'))
        exists[pos,i]=True
        if len(pos)>22:
            q=np.rint(rows.rv.to_numpy(float)*1.e12).astype(np.int64)
            a=np.lib.stride_tricks.sliding_window_view(q,23)
            use=I[pos[22:],i]==1
            j=pos[22:][use]
            d=a[use,:22].sum(axis=1)
            numer=22*a[use,22]-d
            if (d<=0).any() or (numer<=0).any():
                raise ValueError('invalid excess')
            obs[j,i,1]=numer>d
            obs[j,i,6]=numer/d
            for b in (0,1):
                obs[j,i,3+2*b]=np.where(B[j,i]==b,numer>d,-1)
    return state,obs,exists


def trace(obs,exists,ends):
    ans=np.zeros((*exists.shape,3,3,6))
    filters=[Filter() for _ in range(17)]
    start=0
    for end in ends:
        if not start<=end<=len(obs):
            raise ValueError('chunk')
        # Pass only this prefix extension to the recursive calculation.
        block=obs[start:end].copy()
        clock=exists[start:end].copy()
        for i,state in enumerate(filters):
            for t in np.flatnonzero(clock[:,i]):
                x=block[t,i]
                if state.logw is not None or x[0]>=0:
                    ans[start+t,i]=state.step(x)
        start=end
    if start!=len(obs) or not np.isfinite(ans).all():
        raise ValueError('trace')
    return ans


class History:
    def __init__(self,panel,axis,names):
        self.names=names
        x,obs,has=signals(panel,axis,names)
        self.x=x
        self.count=(obs[:,:,:6]>=0).cumsum(axis=0)
        months=axis.astype('datetime64[M]').astype(int)
        cuts={len(axis)}
        for m in np.unique(months[axis>=np.datetime64('2015-01-01')]//3):
            idx=np.flatnonzero(months//3==m)
            cuts.update([idx[0],idx[-1]])
        for stop in sorted(cuts):
            clipped=panel.loc[panel.date<axis[stop]].copy() if stop<len(axis) else panel.copy()
            for a,b in zip(signals(clipped,axis[:stop],names),(x,obs,has)):
                np.testing.assert_array_equal(a,b[:stop])
        self.values=trace(obs,has,sorted(cuts))
        np.testing.assert_array_equal(trace(obs,has,[len(axis)]),self.values)


@lru_cache(maxsize=2)
def panel_data(end):
    panel=source(end)
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    return panel,axis,History(panel,axis,sorted(panel.ticker.unique()))


def extract(axis,raw,names,days,cut,h):
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut or names!=raw.names:
        raise ValueError('history')
    ok=raw.x[ix]>=0
    x=np.zeros((*ok.shape,62))
    start=axis.searchsorted(cut)-1
    if start<0:
        raise ValueError('empty training')
    for j in range(3):
        q=26+j*12
        z=raw.values[ix,:,list(H).index(h+1),j,:]
        x[:,:,q:q+6]=np.where(ok[:,:,None],z,0.)
        x[:,:,q+6:q+12]=ok[:,:,None]
    return x,axis[ix],(raw.x[ix],raw.count[ix]),int(raw.count[start].min())


def describe(tag,block,names,days,axis,net):
    for s,record,counts in zip(days,*net):
        for ticker,v,n in zip(names,record,counts):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,x=v,ready=int(v>=0),
                       nI=n[0],nJ=n[1],nI0=n[2],nJ0=n[3],nI1=n[4],nJ1=n[5])
