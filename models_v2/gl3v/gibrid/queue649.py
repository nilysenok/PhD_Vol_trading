"""К652. Counterfactual thinning on pairs of observed bars only."""
import numpy as np
from .queue646 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,apply,contrast,cosine,panel_data,BITS)


def transform(raw):
    r = np.where(np.isfinite(raw),raw,0.)
    power = np.sqrt((r*r).sum(axis=2,keepdims=True))
    z = np.sqrt(51.)*r/np.where(power>0.,power,1.)
    return np.stack((np.sign(r),z*z,np.maximum(-z,0.)),axis=1)


def graph(raw):
    ok = np.isfinite(raw).astype(float)
    n = np.einsum('tik,tjk->ij',ok,ok)
    z = transform(raw)
    c = np.einsum('taik,tajk->aij',z,z)/(n+51.)
    result = np.concatenate((c,n[None]))
    result[:,np.arange(17),np.arange(17)] = 0.
    return result


def pack24(x):
    return np.concatenate([x[:,:,:5]]+[x[:,:,26+12*j:32+12*j] for j in range(3)]
                          +[x[:,:,32:33]],axis=2)


def action(x,y,left,right,w):
    # days x channels x names. True for donor j in early and recipient i late.
    x = x-x.mean(axis=2,keepdims=True)
    y = y-y.mean(axis=2,keepdims=True)
    a = left[:,None,:]&right[:,:,None]
    n = a.shape[-1]
    a[:,np.arange(n),np.arange(n)] = False
    b = a.swapaxes(-1,-2)
    both = a&b
    counters = np.stack([q.sum(axis=2) for q in (a,b,both)],axis=2)
    p = y[:,:,:,None]*x[:,:,None,:]
    q = p.swapaxes(-1,-2)
    a,b,both = a[:,None],b[:,None],both[:,None]
    l = np.zeros_like(w)
    for i in range(n):
        j = np.flatnonzero(np.arange(n)!=i)
        l[:,i,j] = w[:,i,np.roll(j,-1)]
    def total(z,m=w):
        return (m*z).sum(axis=-1)
    value = np.stack((total(p-q),total(p-q,l),total(both*(p-q)),
                      total(a*p-b*q),total(b*p-a*q),total(p+q)),axis=-1)
    return counters,value.transpose(0,2,1,3)


def evaluate(net,raw,older):
    valid = np.isfinite(raw[:,:,:50:2])&np.isfinite(raw[:,:,1:50:2])
    bits = np.where(valid.sum(axis=1)>=9,(valid*BITS[None,:,None]).sum(axis=1),0)
    z = transform(raw)
    clock = np.isfinite(older)&(older!=0.)
    x = np.zeros((len(raw),17,62))
    scores = np.zeros((len(raw),17,3,6))
    for code in np.unique(bits):
        if not code:
            continue
        ids = np.flatnonzero(code&BITS)
        w = net[:3,ids][:,:,ids]
        days,slots = np.where(bits==code)
        for start in range(0,len(days),512):
            d = days[start:start+512,None]
            k = 2*slots[start:start+512,None]
            left,right = [clock[d,ids,k+j] for j in (0,1)]
            values = [z[d,:,ids,k+j].swapaxes(1,2) for j in (0,1)]
            counts,parts = action(*values,left,right,w)
            np.add.at(x,(d,ids,0),1.)
            np.add.at(x,(d,ids,1),len(ids)-1)
            np.add.at(x,(d,ids,slice(2,5)),counts)
            np.add.at(scores,(d,ids),parts)
    size = x[:,:,1]
    scores /= np.maximum(1.,size)[:,:,None,None]
    x[:,:,26:] = np.concatenate((scores,np.broadcast_to((size>0.)[:,:,None,None],
                            scores.shape)),axis=-1).reshape(len(x),17,36)
    if not np.isfinite(x).all():
        raise ArithmeticError('input')
    return x


def signals(axis,raw,days,cut):
    if (axis[1:]<=axis[:-1]).any() or cut>days[0]:
        raise ValueError('calendar')
    ids = axis.searchsorted(days)-1
    stamps = np.full((len(days),2),np.datetime64('NaT','D'))
    arr = np.full((2,len(days),17,51),np.nan)
    for lag in (0,1):
        stamps[ids>=lag,lag] = axis[ids[ids>=lag]-lag]
        arr[lag,ids>=1] = raw[ids[ids>=1]-lag]
    if np.any(stamps>=days[:,None]):
        raise ValueError('timestamp')
    net = graph(raw[:axis.searchsorted(cut)])
    return evaluate(net,*arr),stamps,net
