"""K611. Compare the same future positions across two XP snapshots."""
import numpy as np
from . import option597 as f, repeat601 as ref, pair591 as p
from .state592 import BREAK

RULES = ('B','XP')+tuple(a+k for a in 'DAT' for k in 'RMEIOJZ')
FIELDS = ['ready','r','o','m','lag','tu','te','W']
SELECT = {}
for a in 'DAT':
    k = len(FIELDS)
    FIELDS.extend(a+s for s in ('x','y','e','r','o'))
    basis = (7,8) if a=='T' else (7,)
    for name,q in zip('RMEIOJZ',((0,),(1,),(2,),(3,),(4,),(3,4),())):
        SELECT[a+name] = basis+tuple(k+i for i in q)


def c(x):
    return x/(1.+abs(x))


def features(prices,donor,tilt):
    r0,r = 2.*np.log(prices[1:]/prices[:-1])
    o0,o = np.log(donor[1:,0]/donor[:-1,1])
    m = np.log(donor[2,0]/donor[1,0])
    now,old = tilt[2],tilt[1]
    cols = np.array([r-o,r-m,r0-o0,r,o])
    signed = c(cols)
    term = signed*c(np.array([now,now,old,now,now]))
    return np.r_[1.,r,o,m,r0-o0,now,old,c(now),signed,abs(signed),term]


def inputs(sub,names,dates,path,grid,cut):
    days = np.unique(sub.date.to_numpy('datetime64[D]'))
    curves = np.zeros((len(days),17,3))
    valid = np.zeros((len(days),17),bool)
    position = np.full((len(days),17),-1,int)
    values = {}
    for d,entry in grid.items():
        if cut<=d<dates[-1]:
            f.bridge(entry)
            values[d] = entry[-1]
    for i,(axis,_,states,v) in enumerate(path):
        data = sub[sub.ticker.eq(names[i])]
        y = data.rv.to_numpy(float)[-len(axis):]
        if not np.array_equal(data.date.to_numpy('datetime64[D]')[-len(axis):],axis):
            raise ValueError('calendar')
        ids = days.searchsorted(axis)
        valid[ids,i] = (y>0)&~((axis==BREAK)&(names[i]=='IRAO'))
        position[ids,i] = np.arange(len(axis))
        raw = np.stack([np.exp(f.logmean(states[:,1:],v,j)) for j in range(1,25)])
        curves[ids,i,:] = np.stack((raw[:-1].mean(axis=0),raw[1:].mean(axis=0),
                                      np.log(raw[22]/raw[0])),axis=1)
    x = np.zeros((len(dates),17,len(FIELDS)))
    masks = np.zeros((len(dates),17),int)
    periods = np.full((len(dates),17,3),np.datetime64('NaT','D'))
    for i,(axis,*_) in enumerate(path):
        for j,k in enumerate(axis.searchsorted(dates)):
            if k<3:
                continue
            triple = axis[k-3:k]
            if triple[0]<cut or any(day not in values for day in triple):
                continue
            ids = days.searchsorted(triple)
            good = valid[ids].all(axis=0)&(np.diff(position[ids],axis=0)==1).all(axis=0)
            if not good[i]:
                continue
            good[i] = False
            masks[j,i] = np.sum(1<<np.flatnonzero(good))
            if good.sum()<12:
                continue
            periods[j,i] = triple
            x[j,i] = features(np.array([values[d] for d in triple]),
                              curves[ids][:,good,:2].mean(axis=1),curves[ids,i,2])
    return x,masks,periods


def past(sub,names,dates,h,xp,x):
    y,tp = p.labels(sub,dates,names,h)
    good = (x[:,:,0]>0.)&np.isfinite(y)&(y>=0.)&~np.isnat(tp)
    good &= ~((tp==BREAK)&(np.array(names)=='IRAO'))
    j,i = np.where(good)
    return i,dates[j],tp[j,i],y[j,i]/xp[j,i],x[j,i]


def estimate(archive,names,cut):
    who,s,v,r,x = [np.concatenate(a) for a in zip(*archive)]
    if (v>=cut).any() or np.isnat(v).any() or (s>=v).any():
        raise ValueError('maturity')
    params,rows = {},[]
    for i,t in enumerate(names):
        ids = who==i
        n = ids.sum()
        for rule,cols in SELECT.items():
            design = x[ids][:,cols]
            if n>=22:
                w,grad = f.solve(design,r[ids])
            else:
                w,grad = np.zeros(len(cols)),0.
            sig = np.linalg.svd(design,compute_uv=False)
            rank = (sig>1.e-10*sig[0]).sum() if len(sig) else 0
            params[i,rule] = n>=22,w
            rows.append(dict(ticker=t,rule=rule,n=n,last=str(v[ids].max()) if n else '',
                     rank=rank,grad=grad,**dict(zip(('b0','b1','b2','b3'),np.pad(w,(0,4-len(w)))))))
    return params,rows


def issue(x,xp,b,params,names):
    pred = dict(B=b,XP=xp)
    counts = []
    for rule,cols in SELECT.items():
        z = xp.copy()
        for i,t in enumerate(names):
            ok,coef = params[i,rule]
            z[:,i] *= np.exp(np.einsum('ij,j->i',x[:,i][:,cols],coef))
            counts.append(dict(ticker=t,rule=rule,active=np.sum(x[:,i,0]>0.) if ok else 0,
                               different=np.sum(abs(z[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])))
        if not (np.isfinite(z)&(z>0.)).all():
            raise ValueError('output')
        pred[rule] = z
    return pred,counts
