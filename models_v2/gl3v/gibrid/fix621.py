"""К624. Conditional early checks of the isolated S32 FX fix."""
from hashlib import sha256
import io
import numpy as np
import pandas as pd
from .open619 import PARENTS,train,admissible,solve
from .screen591 import ROOT

CHANNELS = 'VDR'
MODELS = ('Z','A')+tuple(a+k for a in CHANNELS for k in 'UWFRL')
RULES = PARENTS+MODELS
HASH = {2016:'009733fee77f6c702b85517f6c076c9afb1e96072b1b4985e193af6146d373be',
        2018:'bb120ed380f1d7692d05ca4385eff9d6ec7fa21617bd72df07e08837b63a71f1'}


def currency(yr):
    expected = HASH[yr]
    path = ROOT/'g006/sources/s32'/f'usd{yr}.csv'
    if path.resolve()!=path:
        raise ValueError('link')
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError('fix checksum')
    frame = pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
    d = frame.date.to_numpy('datetime64[D]')
    x = frame.value.to_numpy(float)
    if np.isnat(d).any() or (d[1:]<=d[:-1]).any() or d[-1]>np.datetime64(f'{yr}-12-31'):
        raise ValueError('chronology')
    if not ((x>0.)&np.isfinite(x)).all():
        raise ValueError('fix')
    return d,x


def signals(d,x,days):
    j = d.searchsorted(days-2,side='right')-1
    ok = j>=3
    ok[ok] &= d[j[ok]]>=days[ok]-10
    q = j[ok]
    mat = np.zeros((len(days),7))
    mat[:,0] = ok
    seen = np.full((len(days),4),np.datetime64('NaT','D'))
    seen[ok] = d[q[:,None]-np.arange(4)]
    if (seen>days[:,None]-2).any():
        raise ValueError('time')
    delta = [np.log(x[r]/x[r-1])/np.sqrt((d[r]-d[r-1]).astype(int)) for r in (q,q-1,q-2)]
    for col,(a,b) in enumerate(zip(delta,delta[1:])):
        reverse = np.where(a*b<0.,np.minimum(abs(a),abs(b)),0.)
        mat[ok,1+3*col:4+3*col] = np.column_stack((abs(a),a,reverse))
    return np.repeat(mat[:,None,:],17,axis=1),seen


def design(features,base):
    b = np.log(base['T']/base['XP'])*features[:,:,0]
    return np.concatenate([features,b[:,:,None]],axis=2)


def columns(x,r):
    b = x[...,7]
    if r in ('Z','A'):
        return b[...,None]
    fx = x[...,1+CHANNELS.index(r[0])+3*(r[1]=='L')]
    return np.stack((b,fx) if r[1] in 'UF' else (b,fx,fx*b),axis=-1)


def fit(x,y,w,r):
    a = columns(x,r)
    width = a.shape[1]
    scale = np.ones(width)
    if r not in ('Z',) and r[-1] not in 'UW':
        scale = np.sqrt((a*a*w[:,None]).sum(axis=0)/w.sum())
    z = np.divide(a,scale,out=np.zeros_like(a),where=scale>0.)
    beta,grad = solve(z,y,w)
    return scale,beta,grad


def apply(archive,cut,x,base):
    forecasts = dict(base)
    params = []
    n,last = 0,''
    if archive:
        s,v,V,y,w = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any():
            raise ValueError('maturity')
        n = len(np.unique(s[V[:,0]>0]))
        if len(v):
            last = str(v.max())
    for r in MODELS:
        u = columns(x,r)
        if n>=22:
            scale,beta,grad = fit(V,y,w,r)
        else:
            scale = np.ones(u.shape[2]) if r=='Z' or r[-1] in 'UW' else np.zeros(u.shape[2])
            beta,grad = np.zeros_like(scale),0.
        z = np.divide(u,scale,out=np.zeros_like(u),where=scale>0.)
        forecasts[r] = base['OR']*np.exp(np.einsum('tij,j->ti',z,beta))
        np.testing.assert_array_equal(forecasts[r][x[:,:,0]==0],base['OR'][x[:,:,0]==0])
        row = dict(rule=r,active_days=n,last=last,gradient=grad)
        for i in range(3):
            row['b'+str(i)] = beta[i] if i<len(beta) else 0.
            row['s'+str(i)] = scale[i] if i<len(scale) else 0.
        params.append(row)
    if tuple(forecasts)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in forecasts.values()):
        raise ValueError('prediction')
    return forecasts,params
