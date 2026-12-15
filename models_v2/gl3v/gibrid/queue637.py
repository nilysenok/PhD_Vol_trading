"""К640. Market breadth with fixed members across three neighbouring slots."""
import numpy as np
from .queue636 import (panel_data,matrix,mask,normalized,train,fit,loadings,
                       PARENTS,admissible,BREAK)

CHANNELS = 'MIR'
MODES = 'RLEGU'
MODELS = ('C',)+tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGU']+['C']]


def match(a,b):
    num = 2.*a*b
    den = a*a+b*b
    return np.divide(num,den,out=np.zeros_like(num),where=den>0.)


def peak(raw):
    base = normalized(raw)[0][:,:,2]>0
    valid = np.isfinite(raw)
    live = valid[:,:,:-2]&valid[:,:,1:-1]&valid[:,:,2:]
    sign = np.where(valid,np.sign(raw),0.)
    def others(z):
        return z.sum(axis=1,keepdims=True)-z
    n = others(live.astype(int))
    ok = n>=8
    s0 = others(live*sign[:,:,1:-1])
    score = np.where(ok,abs(s0),0.)
    idx = score.argmax(axis=2)
    a,b = np.indices(idx.shape)
    has = score[a,b,idx]>0.
    k = np.where(has,idx+1,-1)
    count = np.where(has,n[a,b,idx],0)
    s = np.where(has,s0[a,b,idx],0.)
    ready = base&has&live[a,b,idx]
    direction = np.sign(s)
    dot = sign[a,b,idx+1]*direction
    return k,ok.sum(axis=2),count,s,ready,dot,idx,a,b,live,sign


def features(raw):
    k,extent,count,s,ready,dot,idx,a,b,live,sgn = peak(raw)
    centre = np.where(ready,raw[a,b,idx+1],0.)
    def response(j):
        total = live*sgn[:,:,j:j+49]
        peer = (total.sum(axis=1,keepdims=True)-total)[a,b,idx]
        t = np.where(ready,raw[a,b,idx+j],0.)
        return (-match(s,peer),.5*(1.-dot)*np.sign(s)*np.sign(t),
                np.where(dot==1.,-match(centre,t),0.))
    cols = []
    for right,left in zip(response(2),response(0)):
        cols.extend((right,left,abs(right)))
    meta = np.stack((extent,k,ready,count,s),axis=2)
    return np.concatenate((meta,np.where(ready[:,:,None],np.stack(cols,axis=2),0.)),axis=2)


def orientation(raw):
    *_,ready,dot,idx,a,b,live,sign = peak(raw)
    return {name:int(np.sum(ready&(dot==v))) for v,name in [(-1.,'opposite'),(0.,'flat'),(1.,'same')]}


def signals(axis,raw,days,build=features):
    if (axis[1:]<=axis[:-1]).any() or len(raw)!=len(axis):
        raise ValueError('calendar')
    ids = axis.searchsorted(days)-1
    stamps = np.full(len(days),np.datetime64('NaT','D'))
    arr = np.full((len(days),17,51),np.nan)
    use = ids>=0
    stamps[use] = axis[ids[use]]
    arr[use] = raw[ids[use]]
    if np.any(stamps>=days):
        raise ValueError('timing')
    x = build(arr)
    if not np.isfinite(x).all() or (abs(x[:,:,5:])>1.+1.e-12).any():
        raise ArithmeticError('features')
    return x,stamps


def centers(xx,ids,w):
    n = np.bincount(ids,minlength=17)
    m = np.bincount(ids,weights=w,minlength=17)
    c = np.zeros((17,10))
    for j in range(10):
        value = xx[:,5+j] if j<9 else xx[:,0]/49.
        sums = np.bincount(ids,weights=w*value,minlength=17)
        np.divide(sums,m,out=c[:,j],where=m>0.)
        balance = np.bincount(ids,weights=w*(value-c[ids,j])*.5,minlength=17)
        if abs(balance).max()>1.e-10:
            raise ArithmeticError('balance')
    return n,m,c


def transform(x,ids,n,c):
    ready = (x[...,2]>0.)&(n[ids]>0)
    out = {'C':np.where(ready,(x[...,0]/49.-c[ids,9])*.5,0.)}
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
