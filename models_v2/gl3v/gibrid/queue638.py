"""К641. Slot-specific historical controls for a market impulse."""
from .queue637 import peak
from functools import lru_cache
import numpy as np
import pandas as pd
from .queue630 import fit,loadings,PARENTS,admissible
from .joint614 import BREAK
from . import parts522,flow530
from .screen591 import ROOT,source

CHANNELS = 'AIV'
MODES = 'RLEGU'
MODELS = ('C',)+tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGU']+['C']]


def matrix(axis,bars):
    t = bars.timestamp
    m = (t-t.dt.normalize())/pd.Timedelta(minutes=1)
    use = m.between(600,1100)
    k = m[use].to_numpy()
    idx = pd.DatetimeIndex(axis).get_indexer(t[use].dt.normalize())
    if (k%10).any() or (idx<0).any() or t.duplicated().any() or not t.is_monotonic_increasing:
        raise ValueError('grid')
    a,b = bars.loc[use,['open','close']].to_numpy().T
    if not (np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)).all():
        raise ValueError('price')
    arr = np.full((len(axis),51),np.nan)
    arr[idx,((k-600)/10).astype(int)] = np.log(b/a)
    vol = bars.loc[use,'volume'].to_numpy()*b
    if not (np.isfinite(vol)&(vol>=0.)).all():
        raise ValueError('volume')
    cash = np.full_like(arr,np.nan)
    cash[idx,((k-600)/10).astype(int)] = vol
    return np.stack((arr,cash),axis=2)


@lru_cache(maxsize=2)
def panel_data(end):
    panel = source(end)
    names = sorted(panel.ticker.unique())
    days = np.unique(panel.date.to_numpy('datetime64[D]'))
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id.eq('S02')].set_index(['block','ticker'])
    sums = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    values = []
    for name in names:
        bars = flow530.read(name,end,ref)
        row = sums.loc[end,name]
        if len(bars)!=row.rows or parts522.digest(bars)!=row.sha256:
            raise ValueError('source S02')
        check = parts522.read(name,end)
        for field in ('timestamp','close'):
            np.testing.assert_array_equal(bars[field].to_numpy(),check[field].to_numpy())
        values.append(matrix(days,bars))
    return panel,days,mask(days,names,panel,np.stack(values,axis=1))


def mask(days,names,panel,values):
    active = panel.pivot(index='date',columns='ticker',values='rv')[names]
    np.testing.assert_array_equal(active.index.to_numpy('datetime64[D]'),days)
    result = np.where(active.notna().to_numpy()[:,:,None,None],values,np.nan)
    if 'IRAO' in names:
        result[days==BREAK] = np.nan
    return result



def typical(raw,indices):
    r,v = raw[...,0],raw[...,1]
    obs = np.isfinite(r)&np.isfinite(v)&(v>0.)
    h = np.where(obs,abs(r),0.)
    cash = np.where(obs,v,0.)
    count = np.zeros((len(indices),17,51),int)
    a = np.zeros_like(count,dtype=float)
    b = np.zeros_like(a)
    for lag in range(1,23):
        valid = indices>=lag
        idx = indices[valid]-lag
        count[valid] += obs[idx]
        a[valid] += h[idx]
        b[valid] += cash[idx]
    use = (count>=11)&(a>0.)&(b>0.)
    return np.where(use,a/np.maximum(count,1),0.),np.where(use,b/np.maximum(count,1),0.)


def positions(arr,k):
    idx = np.maximum(1,k)[:,:,None]+np.arange(-1,2)
    return arr[np.arange(len(k))[:,None,None,None],np.arange(17)[None,None,:,None],idx[:,:,None,:]]


def scaled(a,b):
    return np.divide(a-b,a+b,out=np.zeros_like(a),where=(a+b)>0.)


def features(raw,indices):
    n = len(indices)
    current = np.full((n,17,51,2),np.nan)
    current[indices>=0] = raw[indices[indices>=0]]
    r,v = current[...,0],current[...,1]
    k,extent,orig,s,ready = peak(r)[:5]
    P,Q = typical(raw,indices)
    R = np.nan_to_num(abs(positions(r,k)))
    V = np.nan_to_num(positions(v,k))
    norms = [(positions(np.roll(P,-shift,axis=2),k),positions(np.roll(Q,-shift,axis=2),k))
             for shift in (0,25)]
    legal = np.isfinite(positions(r,k))&(V>0.)
    for a,b in norms:
        legal &= (a>0.)&(b>0.)
    ok = legal.all(axis=3)&(k[:,:,None]>=0)
    names = np.arange(17)
    own = ok[:,names,names].copy()
    ok[:,names,names] = False
    count = ok.sum(axis=2)
    active = ready&own&(count>=8)
    def peer(z):
        return np.sum(np.where(ok,z,0.),axis=2)/np.maximum(1,count)
    def row(p,q):
        a = scaled(R,p)[:,:,:,1]
        i = scaled(R*q,V*p)[:,:,:,1]
        h = scaled(V,q)
        d = h[:,:,:,2]-h[:,:,:,0]
        u = i[:,names,names]
        w = d[:,names,names]
        return (peer(a),.5*(u-peer(i)),.25*(w-peer(d))),(peer(h[:,:,:,1]),u,.5*w)
    real,e = row(*norms[0])
    fake,_ = row(*norms[1])
    features = np.stack([z for triple in zip(real,fake,e) for z in triple],axis=2)
    meta = np.stack((count,k,active,orig,s),axis=2)
    data = np.concatenate((meta,np.where(active[:,:,None],features,0.)),axis=2)
    stats = dict(initial=int(ready.sum()),active=int(active.sum()),short=int((ready&(count<8)).sum()),
                 personal=int((ready&~own).sum()))
    return data,stats


def signals(axis,raw,days):
    if (axis[1:]<=axis[:-1]).any() or len(raw)!=len(axis):
        raise ValueError('calendar')
    ids = axis.searchsorted(days)-1
    stamps = np.full((len(days),3),np.datetime64('NaT','D'))
    for i,offset in enumerate((0,22,1)):
        mask = ids>=(1 if offset else 0)
        stamps[mask,i] = axis[np.maximum(ids[mask]-offset,0)]
    if np.any(stamps>=days[:,None]):
        raise ValueError('timing')
    x,stats = features(raw,ids)
    if not np.isfinite(x).all() or (abs(x[:,:,5:])>1.+1.e-12).any():
        raise ArithmeticError('features')
    return x,stamps,stats


def train(names,days,features,y,v,base):
    ok = admissible(names,y,v)&(features[:,:,2]>0.)
    i,j = np.where(ok)
    return days[i],v[ok],1./ok.sum(axis=1)[i],j,features[ok],y[ok]/base['XP'][ok]


def centers(xx,ids,w):
    n = np.bincount(ids,minlength=17)
    m = np.bincount(ids,weights=w,minlength=17)
    c = np.zeros((17,10))
    for j in range(10):
        value = xx[:,5+j] if j<9 else xx[:,0]/16.
        sums = np.bincount(ids,weights=w*value,minlength=17)
        np.divide(sums,m,out=c[:,j],where=m>0.)
        balance = np.bincount(ids,weights=w*(value-c[ids,j])*.5,minlength=17)
        if abs(balance).max()>1.e-10:
            raise ArithmeticError('balance')
    return n,m,c


def transform(x,ids,n,c):
    ready = (x[...,2]>0.)&(n[ids]>0)
    out = {'C':np.where(ready,(x[...,0]/16.-c[ids,9])*.5,0.)}
    for i,k in enumerate(CHANNELS):
        for j,suffix in enumerate('RLE'):
            col = 3*i+j
            out[k+suffix] = np.where(ready,(x[...,5+col]-c[ids,col])*.5,0.)
        out[k+'G'] = out[k+'R']
        out[k+'U'] = np.where(ready,x[...,5+3*i]*.5,0.)
    return out


def apply(archive,cut,x,base,control=None):
    pred = dict(base)
    params = []
    n,last = 0,''
    ids,xx,w = np.empty(0,dtype=int),np.empty((0,14)),np.empty(0)
    if archive:
        s,v,w,ids,xx,r = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
    count,mass,c = centers(xx,ids,w)
    rows = [dict(ticker=i,count=count[i],weight=mass[i],
                 **{'x'+str(j):v for j,v in enumerate(c[i])}) for i in range(17)]
    past = transform(xx,ids,count,c)
    now = transform(x,np.arange(17),count,c)
    checks = [transform(a,np.arange(17),count,c) for a in (control or [])]
    for k in MODELS:
        common = k.endswith('G')
        if n>=22 and np.ptp(past[k])>0.:
            b,d,a,t,delta = fit(past[k],r,w,ids,common)
        else:
            b,d,a,t,delta = np.zeros(18),0.,0.,0.,0.
        params.append(dict(rule=k,active_days=n,last=last,norm=d,energy=a,step=t,
                           delta=delta,**{'b'+str(j):v for j,v in enumerate(b)}))
        beta = loadings(b,common)
        den = 1.+now[k]*beta
        if not (np.isfinite(den)&(den>=.5-1.e-14)&(den<=1.5+1.e-14)).all():
            raise ArithmeticError('domain')
        pred[k] = base['XP']/den
        for first in checks:
            n0 = len(first[k])
            np.testing.assert_array_equal(pred[k][:n0],base['XP'][:n0]/(1.+first[k]*beta))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,x,rows
