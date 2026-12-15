"""K566: strictly previous-session peer measurements and mature tail labels."""
import numpy as np
import pandas as pd
from .krug513_515 import BREAK

M = ['peer563_count','peer563_log_level','peer563_log_relative',
     'peer563_log_spread','peer563_frequency','peer563_fraction']


def features(x):
    if (not x.index.equals(pd.RangeIndex(len(x))) or x.duplicated(['ticker','date']).any()
            or x[['ticker','date']].isna().any().any()
            or not x.date.dt.normalize().equals(x.date)):
        raise ValueError('feature keys')
    names=sorted(x.ticker.unique())
    pivots=[x.pivot(index='date',columns='ticker',values=c).reindex(columns=names)
            for c in ('B','rv','jump')]
    dates=pivots[0].index
    b,y,j=[q.to_numpy(float) for q in pivots]
    ordered=x.sort_values(['ticker','date'])
    previous=ordered.groupby('ticker').date.shift().reindex(x.index)
    out=np.zeros((len(x),6))
    for i,name in enumerate(names):
        keep=np.arange(len(names))!=i
        # Slice the receiver out before all reductions and logarithms.
        B,Y,J=b[:,keep],y[:,keep],j[:,keep]
        good=(np.isfinite(B)&(B>0.)&np.isfinite(Y)&(Y>0.)&
              np.isfinite(J)&(J>=0.)&(J<=Y))
        good &= ~((dates.to_numpy()[:,None]==BREAK.to_datetime64())&
                  (np.asarray(names)[keep][None,:]=='IRAO'))
        count=good.sum(axis=1);denominator=np.maximum(count,1)
        level=np.zeros_like(Y);np.log(Y,out=level,where=good)
        ratio=np.ones_like(Y);np.divide(Y,B,out=ratio,where=good)
        relative=np.log(ratio)
        mean=relative.sum(axis=1)/denominator
        centered=np.where(good,relative-mean[:,None],0.)
        fraction=np.zeros_like(Y);np.divide(J,Y,out=fraction,where=good)
        stats=np.column_stack([count/16.,level.sum(axis=1)/denominator,mean,
            np.sqrt(np.sum(centered*centered,axis=1)/denominator),
            np.sum(good&(J>0.),axis=1)/denominator,fraction.sum(axis=1)/denominator])
        stats[count<2,1:]=0.
        rows=np.flatnonzero(x.ticker.to_numpy()==name)
        positions=dates.get_indexer(previous.iloc[rows])
        ready=positions>=0
        out[rows[ready]]=stats[positions[ready]]
    if not np.isfinite(out).all():raise ValueError('peer measurements')
    return pd.DataFrame(out,index=x.index,columns=M)


def classify(g):
    if (not g.index.is_unique or g[['ticker','h','tp','date']].isna().any().any()
            or g.duplicated(['ticker','h','tp']).any()
            or g.duplicated(['ticker','h','date']).any()
            or not g.h.isin([1,5,22]).all() or not g.tp.gt(g.date).all()):
        raise ValueError('label keys')
    valid=(np.isfinite(g.B)&g.B.gt(0.)&np.isfinite(g.jump)&g.jump.ge(0.)&
           ~(g.ticker.eq('IRAO')&g.tp.eq(BREAK)))
    # An undefined own D is not a zero tail. Such rows remain undefined; callers
    # must supply their already admitted mature training support.
    out=pd.DataFrame(np.nan,index=g.index,columns=['Tm','Ti','Tu'])
    q=g.loc[valid]
    d=q.jump/q.B
    if not np.isfinite(d).all():raise ValueError('nonfinite label ratio')
    hit=d.gt(1.).astype(int)
    groups=[q.h,q.tp]
    size=hit.groupby(groups,sort=False).transform('size')
    if size.gt(17).any():raise ValueError('more than seventeen available names')
    other=hit.groupby(groups,sort=False).transform('sum')-hit
    common=other.gt(0)
    personal=~common&size.eq(17)
    unknown=~common&~personal
    tail=np.maximum(d.to_numpy()-1.,0.)
    out.loc[q.index]=tail[:,None]*np.column_stack([common,personal,unknown])
    return out
