"""K709. Transport only normalized conditional shape from K708."""
import numpy as np
from . import queue705 as old
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES

CHANNELS={k:'N'+v for k,v in old.CHANNELS.items()}
MODELS=old.MODELS+['N'+k for k in old.MODELS[1:]]+['G'+v for v in old.CHANNELS.values()]+['NI','GI']
PAIRS=[(r,'XP') for r in CHANNELS.values()]+[('NC00','NI'),('NCP0','NC00'),('NCPM','NCP0')]


def controls(s):
    k=old.CHANNELS[s]
    rivals=old.controls(s)
    return rivals+['N'+r for r in rivals if r in old.MODELS[1:]]+[k,'G'+k,'NI','GI']


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    aliases={k:pred[r] for k,r in keys.items()}
    for row in reciprocal(y,dict(XP=pred['XP'],**aliases)):
        row['signal']=keys[row['signal']]
        yield row


def centers(fit):
    a={i:q['0'][0].sum() for i,q in fit.items()}
    avg=float(np.mean(list(a.values()))) if a else 1.
    if not np.all(np.isfinite([avg,*a.values()])) or min([avg,*a.values()])<=0.:
        raise ValueError('centers')
    return a,avg


def train(v,y,q,c,xp,ask,key,names,out,outer):
    fit=old.train(v,y,q,c,xp,ask,key,names,out,outer)
    a,bar=centers(fit)
    shared=[]
    for i,name in enumerate(names):
        err=0.
        if i in a:
            take=~np.isnat(v[:,i])&(c[:,i,0]==1)
            mean={}
            for k,states in old.states(c[take,i]).items():
                n=len(fit[i][k])
                counts=np.bincount(states,minlength=n)+22./n
                mean[k]=(counts[:,None]*fit[i][k]).sum(0)/(len(states)+22.)
            m=np.array([sum(mean[k][j] for j,k in enumerate(r)) for r in old.MODELS])
            err=np.max(abs(m/a[i]-1.))
            old.close(m/a[i],1.)
            shared.append(m/bar)
        out['normalization'].append(dict(**key,ticker=name,ready=int(i in a),personal=a.get(i,1.),
                                         common=bar,prepared=len(a),error=err))
    if shared:
        old.close(np.mean(shared,axis=0),1.)
    return fit


def predict(fit,c,xp):
    raw=old.predict(fit,c,xp)
    a,bar=centers(fit)
    d=np.ones_like(xp)
    b=d.copy()
    for i,val in a.items():
        valid=c[:,i,0]==1
        d[valid,i]=val
        b[valid,i]=bar
    raw.update({'N'+k:raw[k]/d for k in old.MODELS[1:]})
    raw.update({'G'+k:raw[k]/b for k in old.CHANNELS.values()})
    raw.update(NI=xp/d,GI=xp/b)
    if list(raw)!=MODELS or any(not np.all(np.isfinite(x)&(x>0)) for x in raw.values()):
        raise ValueError('forecast')
    return raw


def interaction(y,pred):
    ok=y>0.
    xp=pred['XP'][ok]
    w=np.broadcast_to(1./(17*ok.sum(0)),ok.shape)[ok]
    def delta(p):
        return y[ok]*(1./xp-1./p)+np.log(xp/p)
    for k in old.CHANNELS.values():
        h=pred[k][ok]
        for mode in 'NG':
            pure=pred[mode+'I'][ok]
            full=pred[mode+k][ok]
            d=xp/pure
            old.close(h/d,full)
            x=delta(h)
            z=delta(pure)
            cross=(d-1.)*(y[ok]/xp-y[ok]/h)
            total=delta(full)
            old.close(x+z+cross,total)
            a,b,c,t=[np.sum(w*g) for g in (x,z,cross,total)]
            old.close(a+b+c,t)
            yield dict(signal=k,mode=mode,raw=a,shift=b,cross=c,total=t)
