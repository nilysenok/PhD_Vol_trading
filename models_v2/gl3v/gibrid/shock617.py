"""К620. Sensitivity of past layer savings to stress in excess depth."""
import numpy as np
from scipy.special import expit
from . import layers616 as old
from .layers616 import query,past,direct,ref,transition,BREAK

CHANNELS = 'CLD'
RULES = ('B','XP','M','I','T','F','P','U','Z','CR','CK','LR','LK','DR','DK')


def shocks(v,name,e,u):
    if np.isnat(v).any() or np.any(e<0.) or not np.isfinite(e).all() or not np.isfinite(u).all():
        raise ValueError('exposure')
    if len(set(zip(v,name)))!=len(v):
        raise ValueError('duplicate')
    _,ix = np.unique(v,return_inverse=True)
    total = int(ix.max()+1) if len(ix) else 0
    # Second largest excess repeated over the group, clipped at own depth.
    top = np.zeros(total)
    np.maximum.at(top,ix,e)
    ties = np.bincount(ix,weights=(top[ix]==e))
    other = np.zeros(total)
    np.maximum.at(other,ix,np.where((top[ix]==e)&(ties[ix]==1),0.,e))
    c = np.minimum(e,other[ix])
    l = e-c
    common = np.sum(u*c[:,None],axis=0)
    local = np.sum((u*l[:,None])**2,axis=0)
    day = np.zeros((total,2))
    np.add.at(day,ix,u*e[:,None])
    return dict(exceed=int((e>0.).sum()),shared=int((c>0.).sum()),solo=int((l>0.).sum()),
                events=int((top>0.).sum()),common=common,squares=local,
                high=day.max(axis=0,initial=0.),raw=day.sum(axis=0))


def saving(dates,x,y,tp,f,names):
    hist,err = old.saving(dates,x,y,tp,f,names)
    ok = (x[:,:,0]>0.)&(y>0)&np.isfinite(y)&~np.isnat(tp)
    ok &= ~((tp==BREAK)&(np.array(names)=='IRAO'))
    rows,cols = np.where(ok)
    r = y[ok]/f['XP'][ok]
    z = np.column_stack([np.log(f[k][ok]/f['XP'][ok]) for k in ('M','I')])
    u = -np.expm1(-z)/ok.sum(axis=1)[rows,None]
    res = shocks(tp[ok],cols,np.maximum(0.,r-4.),u)
    np.testing.assert_allclose((u*r[:,None]-z/ok.sum(axis=1)[rows,None]).sum(axis=0),
                               hist[2][:,1:3].sum(axis=0),atol=1.e-10,rtol=1.e-10)
    return (hist,res),err


def state(history,cut):
    w,row = old.state([h for h,r in history],cut)
    raw = [r for h,r in history]
    for k in ('exceed','shared','solo','events'):
        row[k] = sum(r[k] for r in raw)
    def total(k):
        return sum((r[k] for r in raw),np.zeros(2))
    costs = dict(Z=total('raw'),C=abs(total('common')),L=np.sqrt(total('squares')),
                 D=np.max([np.zeros(2)]+[r['high'] for r in raw],axis=0))
    q = np.array([row['q1'],row['q2']])
    out = {k:w[k] for k in ('F','P','U')}
    for k,a in costs.items():
        row[k+'0'],row[k+'1'] = a
        for key,d in ([(k,a)] if k=='Z' else [(k+'R',a),(k+'K',a[::-1])]):
            out[key] = expit((q-d)/row['scale']) if row['n']>=22 else np.zeros(2)
    return out,row


def issue(x,xp,b,coef,w,names):
    y = xp*np.exp(np.einsum('tij,j->ti',x[:,:,1:],coef))
    log = np.log(y/xp)
    m = log.mean(axis=1,keepdims=True)
    i = log-m
    f = {'B':b,'XP':xp,'M':xp*np.exp(m),'I':xp*np.exp(i),'T':y}
    for key,(a,t) in w.items():
        f[key] = xp*np.exp(a*m+t*i)
    counts = []
    for key in RULES[2:]:
        v = f[key]
        if not (np.isfinite(v)&(v>0)).all():
            raise ValueError('prediction')
        for j,t in enumerate(names):
            changed = np.sum(abs(v[:,j]-xp[:,j])>1.e-14+1.e-10*xp[:,j])
            counts.append(dict(ticker=t,rule=key,different=changed))
    return f,counts
