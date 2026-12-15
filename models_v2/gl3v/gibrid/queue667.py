"""K670: three renewal filters over personal session time."""
from functools import lru_cache
import numpy as np
from . import queue664 as episode
from .screen591 import source
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)

H=np.array([2,6,23])


def survival(n,h):
    return ((n+21.)*(n+22.))/((n+21.+h)*(n+22.+h))


class Filter:
    """Columns are candidate starts. Counter order is S, V, A0, A1."""
    def __init__(self):
        self.logw=None
        self.n=np.zeros((4,0),int)
        self.k=self.n.copy()
        self.prev=np.zeros((3,3))

    def step(self,obs):
        obs=np.asarray(obs)
        size=self.n.shape[1]
        age=np.arange(size+1,0,-1)
        if size:
            hazard=np.stack((2./(age[:-1]+22.),np.full(size,1./23)))[:,None,:]
            reset=np.logaddexp.reduce(self.logw+np.log(hazard),axis=2,keepdims=True)
            lw=np.concatenate([self.logw+np.log1p(-hazard),reset],axis=2)
        else:
            lw=np.zeros((2,3,1))
        z=np.zeros((4,1),int)
        self.n=np.concatenate((self.n,z),axis=1)
        self.k=np.concatenate((self.k,z),axis=1)
        valid=obs>=0
        if not np.isin(obs,[-1,0,1]).all() or valid[2:].sum()>1:
            raise ValueError('invalid observations')
        numer=np.where(obs[:,None]==1,self.k+1,self.n-self.k+1)
        ll=np.where(valid[:,None],np.log(numer/(self.n+2.)),0.)
        lw+=np.stack([ll[0],ll[1],ll[2]+ll[3]])
        top=lw.max(axis=2,keepdims=True)
        a=np.exp(lw-top)
        self.logw=(lw-top)-np.log(a.sum(axis=2,keepdims=True))
        w=np.exp(self.logw)
        if not (w>0.).all() or not (abs(w.sum(axis=2)-1.)<1.e-12).all():
            raise ValueError('weights')
        self.n+=valid[:,None]
        self.k+=(obs==1)[:,None]
        avg=(1.+self.k)/(2.+self.n)
        delta=np.stack((avg[0]-.5,avg[1]-.5,avg[3]-avg[2]))
        stay=survival(age,H[:,None])
        def project(s):
            return ((w[0]*delta)[None,:,:]*s[:,None,:]).sum(axis=2)
        R=project(stay)
        E=(w[0]*delta).sum(axis=1)
        U=((22./23.)**H)[:,None]*(w[1]*delta).sum(axis=1)
        C=(stay[:,None,:]*w[0]).sum(axis=2)*E
        result=np.stack((R,self.prev,np.broadcast_to(E,R.shape),
                         np.broadcast_to(delta[:,0],R.shape),U,C),axis=2)
        self.prev=project(survival(age,1+H[:,None]))
        return result


def signals(frame,axis,names):
    I=episode.indicators(frame,axis,names)
    k=(I==1).sum(axis=1,keepdims=True)-(I==1)
    u=(I<0).sum(axis=1,keepdims=True)-(I<0)
    B=np.where(k>=8,1,np.where(k+u<8,0,-1))
    state=np.where((I>=0)&(B>=0),2*B+I,-1)
    obs=np.full((*I.shape,4),-1,int)
    exists=np.zeros_like(I,bool)
    obs[:,:,0]=I
    obs[:,:,2]=np.where(B==0,I,-1)
    obs[:,:,3]=np.where(B==1,I,-1)
    for i,name in enumerate(names):
        rows=frame.loc[frame.ticker==name]
        pos=axis.searchsorted(rows.date.to_numpy('datetime64[D]'))
        exists[pos,i]=True
        if len(pos)>22:
            q=np.rint(rows.rv.to_numpy(float)*1.e12).astype(np.int64)
            a=np.lib.stride_tricks.sliding_window_view(q,23)
            high=22*a[:,22]>2*a[:,:22].sum(axis=1)
            obs[pos[22:],i,1]=np.where(I[pos[22:],i]==1,high,-1)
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
        self.count=(obs>=0).cumsum(axis=0)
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
                       nS=n[0],nV=n[1],nA0=n[2],nA1=n[3])
