"""Estimate a reference only from the six completed closes and their own volumes."""
import numpy as np
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES,checks,detail as summary,early
from .corridor import coverage,choose,window,regular,preparation,install


def levels(p,h,obs):
    lo,mid,hi,o,c,full=obs
    y=p.close[:,:,h-9:h-3]
    v=p.volume[:,:,h-9:h-3]
    order=y.argsort(2,kind='stable')
    qty=np.take_along_axis(v,order,2)
    cut=(qty.cumsum(2)*2>=qty.sum(2,keepdims=True)).argmax(2)
    pick=lambda a,i:np.take_along_axis(a,i[:,:,None],2)[:,:,0]
    median=pick(y,pick(order,cut))
    both=np.minimum(y[:,:,:3].mean(2),y[:,:,3:].mean(2))
    peak=v.argmax(2)
    active=full&(v>0).all(2)&(lo<=o)&(o<=hi)&(c<lo)
    valid=(peak<3)&(v[:,:,:3].sum(2)>v[:,:,3:].sum(2))
    return dict(A=median,B=both,C=pick(y,peak),T=mid),active,valid


def clocks(p):
    times={k:np.zeros_like(p.present[:,:,0],int) for k in 'ABCT'}
    prices={k:np.full(v.shape,np.nan) for k,v in times.items()}
    for h in range(10,44,3):
        w=window(p,h)
        refs,base,ok=levels(p,h,w)
        for k,r in refs.items():
            first=(times[k]==0)&base&(100*w[4]<99*r)
            if k=='C':
                first&=ok
            times[k][first]=h
            prices[k][first]=r[first]
    return times,prices


def rules(p):
    h,pstar=clocks(p)
    r=install(p,dict(h,W=regular(p)),early)
    p.extra_fields.extend([('initial','i2'),('basis','f8'),('crossed','i2')])
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        i,j=p.first+a['day'],a['j']
        t=h['T'][i,j]
        a['initial']=t if k!='W' and t<=p.entries[k][i,j] else 0
        a['basis']=pstar[k][i,j] if k!='W' else a['center']
        a['crossed']=-1
    old=p.early
    def mark(p,k,i,j,o,q,cfg):
        val=old(p,k,i,j,o,q,cfg)
        x=p.current
        start=int(x['buy'])
        yes=p.close[i,j,start:51]>=x['basis']
        if yes.any():
            x['crossed']=start+int(yes.argmax())
        return val
    p.early,p.prepare=mark,prepare
    return r


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    for k in 'ABCT':
        v=np.zeros((2,2,2),np.int64)
        for a in b[k][b[k]['q']>0]:
            v[int(a['day']>=p.split),int(0<=a['crossed']<a['sell'])]+=[1,a['net']]
        z[k]['recovered']=v/[1,100]
    return z


def power(k,s):
    t=s['extra'][k]['composition']
    return coverage(s,'TW') and min(t[:,2,0])>=20 and min(t[:,[0,1,3],0].sum(1))>=10
