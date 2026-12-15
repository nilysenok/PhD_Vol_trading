"""К626. Exposure stability for fixed historical vintages."""
import numpy as np
from . import load622 as prev
from .fix621 import PARENTS,signals,currency,design,admissible

CHANNELS = 'TJE'
MODELS = ('A','G','F','U')+tuple(a+k for a in CHANNELS for k in 'RCLK')
RULES = PARENTS+MODELS
PAIRS = [('U','F')]+[(a+'R','U') for a in CHANNELS]


def train(names,days,x,y,v,f,fix):
    sample = prev.train(names,days,x,y,v,f)
    stamps = fix[days.searchsorted(sample[0])]
    if np.isnat(stamps).any() or (stamps>sample[0]-2).any() or (stamps<sample[0]-10).any():
        raise ValueError('fix timestamp')
    return sample+(stamps,)


def totals(r,x,j,day,group,m):
    scores = []
    for pos,k in enumerate('VDR'):
        q = prev.component(r,k)
        e = q-(np.bincount(day,weights=q)/np.bincount(day))[day]
        scores.append((x[:,pos]*e,x[:,pos]**2*r))
    return np.array([[np.bincount(17*group+j,weights=y,minlength=17*m).reshape(m,17)
                      for y in pair] for pair in scores]).transpose(2,3,0,1)


def slopes(sums):
    a = sums[...,0]/(22.+sums[...,1])
    return a-a.mean(axis=-2,keepdims=True)


def shrink(stats,groups):
    agg = np.zeros((int(groups.max())+1,17,3,2))
    np.add.at(agg,groups,stats)
    total = stats.sum(axis=0)
    alts = slopes(np.concatenate((total[None,:,:,:],total-agg)))
    near = np.clip(np.zeros((17,3)),alts.min(axis=0),alts.max(axis=0))
    return near-near.mean(axis=0)


def matrices(stats):
    m = len(stats)
    mid = m//2
    return dict(U=slopes(stats.sum(axis=0)),TR=slopes(stats[mid:].sum(axis=0)),
                TK=slopes(stats[:mid].sum(axis=0)),JR=shrink(stats,np.arange(m)//5),
                JK=shrink(stats,np.arange(m)%((m+4)//5)))


def bound(x,limits):
    ratio = np.divide(abs(x),limits,out=np.zeros_like(x),where=limits>0.)
    return np.clip(x,-limits,limits),x/np.maximum(1.,ratio.max(axis=1,keepdims=True))


def apply(archive,cut,x,base,names):
    parent,params,scale,personal = prev.apply([a[:-1] for a in archive],cut,x,base,names)
    out = {k:parent[k] for k in RULES[:8]}
    m = 0
    if archive:
        s,v,j,raw,y,w,fix = [np.concatenate(t) for t in zip(*archive)]
        unique,group = np.unique(fix,return_inverse=True)
        m = len(unique)
    ready = params[0]['active_days']>=22 and m>=2
    valid = (x[:,0,0]>0)&ready
    q = np.zeros((len(x),3))
    old = q
    limits = np.zeros(3)
    ms = {rule:np.zeros((17,3)) for rule in ('U','TR','TK','JR','JK')}
    if ready:
        mu,sd = [np.array([a[k] for a in scale]) for k in ('mu','sd')]
        cols = [7,1,2,3,4,5,6]
        new = prev.standard(x[:,0,cols],mu,sd)
        q,old = new[:,2:5],new[:,5:8]
        z = prev.standard(raw[:,cols],mu,sd)
        limits = abs(z[:,2:5]).max(axis=0)
        beta = [params[1]['b'+str(i)] for i in range(5)]
        c = np.array([a['a'] for a in personal if a['rule']=='F'])
        r = y*np.exp(-np.einsum('ij,j->i',z[:,:5],beta))*np.exp(-c[j])
        day = np.unique(s,return_inverse=True)[1].ravel()
        ms = matrices(totals(r,z[:,2:5],j,day,group.ravel(),m))
        for idx,k in enumerate('VDR'):
            check = [a['a'] for a in personal if a['rule']==k+'R']
            np.testing.assert_allclose(ms['U'][:,idx],check,atol=1.e-12,rtol=1.e-12)
    box,ray = bound(q,limits)
    def forecast(a,signal):
        delta = np.einsum('ik,tk->ti',a,signal)/3.
        np.testing.assert_allclose(delta.mean(axis=1),0.,atol=1.e-12)
        return out['F']*np.exp(np.where(valid[:,None],delta,0.))
    out['U'] = forecast(ms['U'],q)
    for k in CHANNELS:
        a = ms['U'] if k=='E' else ms[k+'R']
        main = box if k=='E' else q
        out[k+'R'] = forecast(a,main)
        out[k+'C'] = forecast(np.roll(a,-1,axis=0),main)
        out[k+'L'] = forecast(a,bound(old,limits)[0] if k=='E' else old)
        out[k+'K'] = forecast(a,ray) if k=='E' else forecast(ms[k+'K'],q)
    if tuple(out)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in out.values()):
        raise ValueError('prediction')
    rows = [dict(rule=r,ticker=t,**dict(zip('VDR',a))) for r,mat in ms.items() for t,a in zip(names,mat)]
    envelope = [dict(m=m,outside=int((valid&(abs(q)>limits).any(axis=1)).sum()),
                     **dict(zip('VDR',limits)))]
    return out,params,scale,personal,rows,envelope
