"""K755. Cross the classification of an event and the unit of its size."""
import numpy as np
from . import queue743 as r,queue750 as z,queue751 as f
from .screen591 import metrics

CODES='BADGVM'


def sensitivity(lo,hi,p):
    if min(lo,hi)<=0 or not 0<p<1:
        raise ValueError('zero')
    a,b=float(p).as_integer_ratio()
    num=b*(hi-lo)
    den=b*lo+a*(hi-lo)
    assert den>0 and -b*den<=num*(b-a) and num*a<=b*den
    return num/den


def prepare(y,d,m):
    raw=[v*10**32 for v in y]
    high=[int(22*q>2*t) for q,t in zip(y,d)]
    def fixed(values):
        n=sum(high)
        total=sum(values)
        hit=sum(v for v,k in zip(values,high) if k)
        return (total-hit)*n,hit*(len(values)-n)
    _,old=z.masks(y,d,m)
    A,D,M=(f.distribution(y,u) for u in ([1]*len(y),d,m))
    by_market=[0]
    for j in M[0].order:
        by_market.append(by_market[-1]+raw[j])
    size=[f.even(q,t) for q,t in zip(raw,m)]
    return A,D,M,(M[0],by_market),fixed(raw),fixed(size),old


def point(state,D,M,p):
    a,d,m,g,base,value,old=state
    assert d[0].above(D,D)==old
    total=a[1][-1]
    units=(D*d[1][-1],M*m[1][-1])
    moments=(base,f.moments(a,D,1),f.moments(d,D,D),f.moments(g,D,M),value,f.moments(m,D,M))
    if not 0<p<1 or min(min(x) for x in moments)<=0 or min(total,*units)<=0:
        return None
    K=[sensitivity(lo,hi,p) for lo,hi in moments]
    assert min(K[1],K[2],K[5])>0
    return K,[t/total for t in units]


def issue(past,base,raw,tape,cut,keep,probs,xp):
    p=probs['U']
    K=np.zeros((*p.shape,len(CODES)))
    ratio=np.ones((*p.shape,2))
    live=np.zeros_like(keep)
    market=z.market(raw)[:,2]
    for i in range(17):
        state=prepare(*z.personal(past,base,i,tape,cut))
        for j in np.flatnonzero(keep[:,i]):
            pair=point(state,int(raw[j,i,int(base=='R')]),int(market[j]),p[j,i])
            if pair is not None:
                K[j,i],ratio[j,i]=pair
                live[j,i]=True
    actions={}
    for rule in r.RULES[1:]:
        delta=probs[rule]-p
        actions[base+rule+'C']=delta
        for j,code in enumerate(CODES):
            actions[base+rule+code]=delta*K[:,:,j]
    for a in actions.values():
        live &= 1+a>0
    info=dict(active=keep.sum(),refused=(keep&~live).sum())
    info.update({c:((K[:,:,j]<0)&live).sum() for j,c in enumerate(CODES)})
    forecasts={base+c+'0':xp*np.where(live,ratio[:,:,j],1.) for j,c in enumerate('DM')}
    forecasts.update({k:f.forecast(xp,np.where(live,a,0.)) for k,a in actions.items()})
    return forecasts,info


def decomposition(loss,u):
    root,group,value,final=[loss[u+x] for x in 'BGVM']
    return root-group,root-value,group+value-final-root


def evaluate_days(y,v,forecasts,loss,daily):
    ok=y>0
    dates,ix=np.unique(v[ok],return_inverse=True)
    wt=1./(17*ok.sum(0))[np.nonzero(ok)[1]]
    per={}
    for name,value in forecasts.items():
        q=metrics(y,value)[0][ok]
        t=np.bincount(ix,weights=wt*q)
        assert abs(t.sum()-loss[name])<1.e-11
        daily.write(t.astype('<f8').tobytes())
        per[name]=t
    for name,t in list(per.items())[5:]:
        ref=name[:3]+'B' if len(name)==4 and name[-1] in 'ADGVM' else 'XP'
        contrib=per[ref]-t
        gain=contrib.sum()
        flips=int((np.sign(gain)*(gain-contrib)<-1.e-12).sum()) if abs(gain)>1.e-12 else 0
        yield dict(rule=name,ref=ref,gain=gain,dates=len(t),win=(contrib>1.e-12).sum(),flips=flips)
