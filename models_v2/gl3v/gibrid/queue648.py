"""К651. Predict on the prior session without conditioning on future rows."""
import numpy as np
from . import tetrad648 as t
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
    s,v,mismatch = t.mature(rv[:before],z[:before],h)
    d = axis.searchsorted(days)-1
    aligned = np.full((len(days),2),np.datetime64('NaT','D'))
    for lag in (0,1):
        aligned[d>=lag,lag] = axis[d[d>=lag]-lag]
    if np.any(aligned>=days[:,None]):
        raise ValueError('timestamp')
    out = np.zeros((len(days),17,62))
    use = d>=1
    use[use] = np.isfinite(z[d[use]]).all(axis=1)&np.isfinite(z[d[use]-1]).all(axis=1)
    use &= len(s)>=22
    pos = (z[v]>0.).astype(int)
    joint = np.einsum('ti,tj->ij',pos,(z[s-1]>0.).astype(int))
    meta = (len(s),mismatch,str(axis[v[-1]]) if len(s) else '')
    history = []
    for j,key in enumerate(CHANNELS):
        target = z[v] if key!='V' else np.maximum(z[v],0.)**2
        c = t.cov(target,t.inputs(z,s-1,key))
        xx = t.inputs(z,d[use],key)
        features,(w,n,r,ref) = t.act(c,xx)
        out[use,:,26+12*j:32+12*j] = features
        out[use,:,32+12*j:38+12*j] = 1.
        def both(a):
            p = a[t.I,t.J]
            return [p[:,0],p[:,1] if p.shape[1]==2 else np.zeros(len(t.I))]
        history.append(np.column_stack([*both(c),*both(r),ref,n[t.I],*both(w[0]),
            *both(w[1]),*both(w[2]),pos.sum(axis=0)[t.I],joint[t.I,t.J]]))
    return out,aligned,np.stack(history),meta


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


FIELDS = 'c0 c1 r0 r1 H active w0 w1 l0 l1 e0 e1 positive joint'.split()


def describe(key,names,net,meta):
    size,shift,last = meta
    for ch,values in zip(CHANNELS,net):
        for i,j,row in zip(t.I,t.J,values):
            yield dict(**key,signal=ch,left=names[i],right=names[j],n=size,shift=shift,
                       last=last,**dict(zip(FIELDS,row)))
