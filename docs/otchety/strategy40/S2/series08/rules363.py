"""One half-sale during the extension only, following the first observable event."""
import numpy as np
from decimal import Decimal
from k12dev import past
from book import cents
from .split import FILES,VARIABLE,GROUPS,PAIRS,trade,checks,detail as summary,power,make


def prepare(p):
    p.flow=np.where(p.present[:,:,45],np.nansum(p.low[:,:,:46]*p.volume[:,:,:46],2),np.nan)
    p.typical=past(p.flow,20,40)
    col=np.max(np.where(p.present,np.arange(54),-1),axis=2)
    p.last=np.take_along_axis(p.close,col[:,:,None],axis=2)[:,:,0]


def choice(p,k,i,j,o,q,lot,cfg):
    part=q//(2*lot)*lot
    if k=='T':
        return 224,part
    if k=='U' or not part:
        return 0,0
    for h in range(4,8):
        t=i+h
        if k=='C':
            e=p.close[t,j,45]
            if e>=p.raw[i,j] and e>o and p.flow[t,j]>p.typical[t,j]:
                return h*54+46+cfg.delay,part
        elif h>=5:
            if k=='A' and p.open[t,j,0]<p.last[t-1,j]:
                return h*54+2+cfg.delay,part
            if k=='B':
                g=p.close[t,:,0]
                z=p.last[t-1]
                if g[j]<z[j] and np.isfinite(g+z).all() and (g<z).sum()>=10:
                    return h*54+2+cfg.delay,part
    return 0,0


def rules(p):
    prepare(p)
    return make(p,choice,False)


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    for k in 'ABC':
        a=np.zeros((2,4),np.int64)
        for x,t in zip(b[k],b['T']):
            if x['trim_q']:
                d=int(x['day'])
                h,slot=divmod(int(x['trim_due'])-cfg.delay,54)
                px=p.close[p.first+d+h,x['j'],slot-1]
                if k=='A':
                    px=p.open[p.first+d+h,x['j'],0]
                elif k=='B':
                    px=p.close[p.first+d+h,x['j'],0]
                mark=cents(Decimal(str(px))*int(x['q']))-x['debit']-x['fee_buy']
                a[int(d>=p.split)]+=[mark,x['net']-mark,x['net']-t['net'],t['net']]
        z[k].update(event=a/100)
    return z
