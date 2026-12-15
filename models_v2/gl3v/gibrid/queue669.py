"""K672: exposure of marked renewals over personal session time."""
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


from . import queue668 as previous

FIELDS='donors B B0 m m0 eS eV eA prev'.split()


def units(frame,axis,names,known):
    B=np.full(known.shape,np.nan)
    B0=B.copy()
    A=B.copy()
    prev=np.zeros_like(known)
    for i,name in enumerate(names):
        rows=frame.loc[frame.ticker==name]
        pos=axis.searchsorted(rows.date.to_numpy('datetime64[D]'))
        q=np.rint(rows.rv.to_numpy(float)*1.e12).astype(np.int64)
        good=(rows.rv.to_numpy(float)>0.)&~((name=='IRAO')&(axis[pos]==BREAK))
        if len(q)<22:
            continue
        win=np.lib.stride_tricks.sliding_window_view
        ok=win(good,22).all(axis=1)
        if not ok.any():
            continue
        means=win(q,22).sum(axis=1)/22.
        first=np.flatnonzero(ok)[0]
        if axis[pos[first+21]]>=np.datetime64('2015-01-01'):
            raise ValueError('late baseline')
        B0[pos[first+21]+1:,i]=means[first]
        j=pos.searchsorted(np.arange(len(axis)))-22
        use=(j>=0)&ok[np.maximum(0,j)]
        B[use,i]=means[j[use]]
        A[use,i]=B[use,i]
        both=use&(j>0)&ok[np.maximum(j-1,0)]
        prev[both,i]=True
        A[both,i]=(21.*means[j[both]-1]+q[j[both]+21])/22.
    if len(axis) and axis[-1]>=np.datetime64('2015-01-01') and np.isnan(B0[-1]).any():
        raise ValueError('no baseline')
    out=np.full((*known.shape,len(FIELDS)),-1.)
    relative=B/B0
    for i in range(17):
        take=known[:,i]
        if not take.any():
            continue
        peers=relative[take][:,np.arange(17)!=i]
        donors=np.isfinite(peers).sum(axis=1)
        M=np.ones(len(peers))
        pick=donors>=8
        if pick.any():
            M[pick]=np.nanmedian(peers[pick],axis=1)
        b,b0=B[take,i],B0[take,i]
        e=np.stack([b/b0,b/(b0*(M/M[0])),b/A[take,i]])
        if not (np.isfinite(e)&(e>0)).all():
            raise ValueError('scale')
        out[take,i]=np.column_stack([donors,b,b0,M,M[0]*np.ones_like(M),*e,prev[take,i]])
    return out


class Filter:
    def __init__(self):
        self.logw=None
        self.n=np.zeros(0,int)
        self.k=np.zeros(0,int)
        self.t=np.zeros((4,0))

    def step(self,obs):
        flag,z=obs[0],obs[6]
        exposure=obs[7:10] if flag>=0 else np.ones(3)
        size=len(self.n)
        age=np.arange(size+1,0,-1)
        if size:
            hazard=np.broadcast_to(2./(age[:-1]+22.),(7,size)).copy()
            hazard[4:]=1./23
            reset=np.logaddexp.reduce(self.logw+np.log(hazard),axis=1,keepdims=True)
            lw=np.concatenate([self.logw+np.log1p(-hazard),reset],axis=1)
        else:
            lw=np.zeros((7,1))
        self.n=np.append(self.n,0)
        self.k=np.append(self.k,0)
        self.t=np.concatenate([self.t,np.zeros((4,1))],axis=1)
        if flag>=0:
            numer=self.k+1 if flag==1 else self.n-self.k+1
            ll=np.log(numer/(self.n+2.))
            if flag==1:
                if not (z>0 and (exposure>0).all()):
                    raise ValueError('nonpositive mark')
                marks=np.r_[z,exposure*z][:,None]
                # Jacobian is constant over candidate ages and cancels.
                joint=ll+log_density(self.k,self.t,marks)
                lw+=np.concatenate([joint,joint[1:]],axis=0)
                self.t+=marks
                self.k+=1
            else:
                lw+=ll
            self.n+=1
        top=lw.max(axis=1,keepdims=True)
        a=np.exp(lw-top)
        self.logw=(lw-top)-np.log(a.sum(axis=1,keepdims=True))
        w=np.exp(self.logw)
        if not (w>0.).all() or not (abs(w.sum(axis=1)-1.)<1.e-12).all():
            raise ValueError('weights')
        delta=((1.+self.k)/(2.+self.n))*((1.+self.t)/(1.+self.k))-.5
        raw=((w[:4]*delta)[None,:,:]*survival(age,H[:,None])[:,None,:]).sum(axis=2)
        R=raw[:,1:]
        L=np.broadcast_to(raw[:,:1],R.shape)
        E=exposure*(L+.5)-.5
        G=np.broadcast_to(np.log(exposure),R.shape)
        U=((22./23.)**H)[:,None]*(w[4:]*delta[1:]).sum(axis=1)
        C=np.broadcast_to(delta[1:,0],R.shape)
        return np.stack((R,L,E,G,U,C),axis=2)


def signals(frame,axis,names):
    x,obs,exists=previous.signals(frame,axis,names)
    scales=units(frame,axis,names,obs[:,:,0]>=0)
    return x,np.concatenate((obs,scales[:,:,5:8],scales),axis=2),exists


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
        self.scales=obs[:,:,10:]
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
    return x,axis[ix],(raw.x[ix],raw.count[ix],raw.scales[ix]),int(raw.count[start].min())


def describe(tag,block,names,days,axis,net):
    for s,record,counts,e in zip(days,*net):
        for ticker,v,n,row in zip(names,record,counts,e):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,x=v,ready=int(v>=0),
                       nI=n[0],nJ=n[1],nI0=n[2],nJ0=n[3],nI1=n[4],nJ1=n[5],**dict(zip(FIELDS,row)))
