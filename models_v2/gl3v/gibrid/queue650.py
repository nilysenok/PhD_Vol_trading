"""К653. Predict on the prior session without conditioning on future rows."""
import numpy as np
from . import tetrad648 as t, paths650 as paths
from .screen591 import source
from .queue646 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,apply,contrast,cosine)


def panel_data(end):
    panel = source(end)
    p = panel.pivot(index='date',columns='ticker',values='rv')
    return panel,p.index.to_numpy('datetime64[D]'),p[sorted(p)].to_numpy(float)


def pack19(x):
    return np.concatenate([x[:,:,26+12*j:32+12*j] for j in range(3)]+[x[:,:,32:33]],axis=2)


def signals(axis,rv,names,days,cut,h):
    if (axis[1:]<=axis[:-1]).any() or cut>days[0]:
        raise ValueError('calendar')
    before = axis.searchsorted(cut)
    stop = axis.searchsorted(days[-1])
    z = t.histories(axis[:stop],rv[:stop],names)
    a,center,q,ix,valid = paths.fit(z[:before])
    meta = (len(ix),str(axis[ix[-1]+1]) if len(ix) else '',q)
    d = axis.searchsorted(days)-1
    aligned = np.full(len(days),np.datetime64('NaT','D'))
    aligned[d>=0] = axis[d[d>=0]]
    if np.any(aligned>=days):
        raise ValueError('timestamp')
    out = np.zeros((len(days),17,62))
    use = d>=0
    use[use] = np.isfinite(z[d[use]]).all(axis=1)
    use &= valid
    initial = z[d[use]]
    w,memory = [np.stack(parts) for parts in zip(*(paths.routes(m,h+1) for m in a))]
    features = paths.apply(a[0],w,initial-center,(initial>0.).astype(float))
    if not np.isfinite(features).all():
        raise ValueError('features')
    for j in range(3):
        out[use,:,26+12*j:32+12*j] = features[:,:,j,:]
        out[use,:,32+12*j:38+12*j] = 1.
    net = np.stack((np.broadcast_to(center[None,:,None],a.shape),a,
                    w[:,0],w[:,1],w[:,2],w[:,6],w[:,7],w[:,8],
                    w[:,3],np.broadcast_to(memory[:,:,None],a.shape)),axis=-1)
    return out,aligned,net,meta


def extract(axis,raw,names,days,cut,h):
    features,aligned,net,meta = signals(axis,raw,names,days,cut,h)
    for n in (1,len(days)):
        stop = axis.searchsorted(days[n-1])
        first,prev,old,info = signals(axis[:stop],raw[:stop],names,days[:n],cut,h)
        np.testing.assert_array_equal(features[:n],first)
        np.testing.assert_array_equal(aligned[:n],prev)
        np.testing.assert_array_equal(net,old)
        assert info==meta
    return features,aligned,net,meta


FIELDS = 'center A O P T O1 P2 T2 external memory'.split()


def describe(key,names,net,meta):
    size,last,q = meta
    for ch,values in zip(('full','rank'),net):
        for i,left in enumerate(names):
            for j,right in enumerate(names):
                yield dict(**key,model=ch,left=left,right=right,n=size,last=last,q=q,
                           **dict(zip(FIELDS,values[i,j])))
