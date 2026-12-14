"""Индивидуальные веса и реакции с частичным объединением истории."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import DATA,run
from .krug141_143 import KEY,ENDS
from .state66 import source,design

K = (5,22,63)


@lru_cache(None)
def inputs(period,h):
    frames = []
    for n in (147,148,149):
        x = pd.read_parquet(DATA/f'krug_{n}/H{n}_W75_{period}_h{h}.parquet')
        if frames:
            pd.testing.assert_frame_equal(x[KEY+['M','L']],frames[0][KEY+['M','L']],check_exact=True)
        frames.append(x)
    p = frames[0]
    d = .75*np.mean([x.J for x in frames],axis=0)
    z = pd.read_parquet(DATA/f'krug_141/H141_N22_{period}_h{h}.parquet',columns=KEY+['Z'])
    pd.testing.assert_frame_equal(z[KEY],p[KEY],check_exact=True)
    s = design(source(ENDS[period]),p[KEY])
    flags = s.jump_share.ge(.5).astype(int)+2*z.Z.ge(np.log(2)).astype(int)+4*(d>0)
    return p.drop(columns=['J','H147_W75']).assign(D=d,state=flags)


def warmup():
    for period in ENDS:
        for h in (1,5,22):
            inputs(period,h)


def sums(p,values,by=(),mask=None):
    if not p.tp.gt(p.date).all():
        raise ValueError('Хронология')
    data = pd.DataFrame(values,index=p.index)
    out = np.zeros(data.shape)
    groups = p.groupby(list(by)).indices.values() if by else [np.arange(len(p))]
    for idx in groups:
        pos = idx if mask is None else idx[np.asarray(mask)[idx]]
        if not len(pos):
            continue
        g = data.iloc[pos].groupby(p.tp.iloc[pos].to_numpy()).sum().cumsum()
        loc = g.index.searchsorted(p.date.iloc[idx],side='left')
        out[idx] = np.vstack([np.zeros(data.shape[1]),g.to_numpy()])[loc]
    return out.T


def estimates(p,n):
    r = p.rv/(p.M*p.L+p.D)
    own = ('ticker',)
    if n!=151:
        a = p.M*(p.f_harj-p.L)/(p.M*p.L+p.D)
        terms = dict(g=(r-1).clip(-1,7)*a,H=a**2)
        g,H = sums(p,terms)
        gi,hi = sums(p,terms,own)
        W = np.clip(g/(17+H),0,1)
    if n!=150:
        errors = dict(e=r.clip(1/8,8),count=1.)
        ei,ni = sums(p,errors,own)
        if n==151:
            flags = [p.state.to_numpy()&j!=0 for j in (1,2,4)]
            hist = [sums(p,errors,own,m) for m in flags]
        else:
            e,c = sums(p,errors)
            es,ns = sums(p,errors,('state',))
            eis,nis = sums(p,errors,('ticker','state'))
            G = (170+e)/(170+c)
            Gs = (17*G+es)/(17+ns)
    for k in K:
        w = np.zeros(len(p)) if n==151 else np.clip((gi+k*W)/(hi+k),0,1)
        if n==150:
            C = np.ones(len(p))
        elif n==151:
            u = (ei+k)/(ni+k)
            z = sum(np.where(mask,np.log((v+k*u)/(count+k)/u),0.) for mask,(v,count) in zip(flags,hist))
            C = np.exp(z/np.maximum(np.sum(flags,axis=0),1))
        else:
            ui = (ei+k*G)/(ni+k)
            C = np.sqrt((k*ui*Gs/G+eis)/(k+nis))
        f = (p.M*((1-w)*p.L+w*p.f_harj)+p.D)*C
        yield f'P{k}',p.assign(w=w,C=C,**{f'H{n}_P{k}':f})


def calculate(base,period,h,n):
    p = inputs(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return dict(estimates(p,n))


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'частичное объединение по бумаге, идея после full и 2019')
