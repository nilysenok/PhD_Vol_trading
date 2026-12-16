"""Production scaffold: fixed-cut RV filter with causal online updates. No reader."""
import numpy as np
import pandas as pd
from . import revisions596 as ref, state592


class AnnualState:
    def __init__(self,prefix,names,cut):
        self.names=tuple(names);self.cut=np.datetime64(cut,'D');self.origin=self.cut
        self._validate(prefix,self.cut)
        path=ref.trajectory(prefix,list(names),self.cut)
        self.state=np.stack([a[2][:,-1] for a in path],axis=1)[:,:,None]
        prior=[];self.days=[];self.values=[]
        for name in names:
            g=prefix[prefix.ticker==name]
            days=g.date.to_numpy('datetime64[D]');raw=g.rv.to_numpy(float).copy()
            self.days.append(days);self.values.append(raw.copy())
            if name=='IRAO':raw[days==state592.BREAK]=np.nan
            prior.append(raw)
        self.parameters=state592.fit(prior)[1][:,2]
        self.parameters.flags.writeable=False
        self.q=self.parameters[:,0:1];self.v=self.parameters[:,1:2]

    def _validate(self,prefix,origin):
        if set(prefix.ticker.unique())!=set(self.names):raise ValueError('universe')
        if prefix.duplicated(['ticker','date']).any():raise ValueError('duplicate raw key')
        if not (np.isfinite(prefix.rv)&(prefix.rv>=0)).all():raise ValueError('raw RV quality')
        if not (prefix.date.to_numpy('datetime64[D]')<origin).all():
            raise ValueError('query raw view contains current/future observations')

    def advance(self,prefix,origin):
        origin=np.datetime64(origin,'D')
        if origin<self.origin:raise ValueError('state cannot rewind')
        self._validate(prefix,origin)
        records=[]
        for i,name in enumerate(self.names):
            g=prefix[prefix.ticker==name]
            days=g.date.to_numpy('datetime64[D]');raw=g.rv.to_numpy(float)
            n=len(self.days[i])
            if not np.array_equal(days[:n],self.days[i]) or not np.array_equal(raw[:n],self.values[i]):
                raise ValueError('raw prefix changed or dropped history')
            if len(days)<n or (np.diff(days)<=np.timedelta64(0,'D')).any():raise ValueError('raw order')
            records.append((i,name,days,raw,n))
        next_state=self.state.copy()
        for i,name,days,raw,n in records:
            for day,value in zip(days[n:],raw[n:]):
                if name=='IRAO' and day==state592.BREAK:value=np.nan
                next_state[:,i:i+1]=state592.update(next_state[:,i:i+1],self.q[i:i+1],
                                                  self.v[i:i+1],np.array([value]))
        self.state=next_state
        for i,_,days,raw,_ in records:
            self.days[i]=days.copy();self.values[i]=raw.copy()
        self.origin=origin
        return np.stack([np.exp(ref.logmean(self.state[:,:,0],self.v[:,0],h+1))
                         for h in (1,5,22)],axis=-1)[None,:,:]


def strict_prefix(frame,origin):
    """Synthetic/helper slicing only; actual provider must enforce availability."""
    return frame.loc[frame.date<pd.Timestamp(origin)].sort_values(['ticker','date']).copy()
