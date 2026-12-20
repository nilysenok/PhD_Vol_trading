"""Supply in shares, relative only to the same security within the same day."""
import numpy as np
from .corridor import departure,install,preparation,regular,TIMES,window
from .select import early,checks as required
from .rules385 import GROUPS,PAIRS,VARIABLE,MATCH,FILES as BASE,detail as describe,power
from .rules384 import timing

FILES=(*BASE,'rules384.py','rules385.py','verify_impulse.py','test_impulse.py')


def forms(p,h):
    v=p.volume[:,:,h-9:h]
    now=v[:,:,6:]
    a=now.sum(2)<np.minimum(v[:,:,:3].sum(2),v[:,:,3:6].sum(2))
    b=(now[:,:,0]>v[:,:,:6].max(2))&(np.diff(now,axis=2)<0).all(2)
    b&=p.close[:,:,h-3]<p.open[:,:,h-3]
    steps=np.abs(np.diff(p.close[:,:,h-3:h],axis=2,prepend=p.open[:,:,h-3:h-2]))
    c=(np.diff(now,axis=2)>0).all(2)&(steps[:,:,2]<steps[:,:,:2].min(2))
    return (v>0).all(2),a,b,c


def calendar(p):
    reg=regular(p)
    z={k:np.zeros_like(reg) for k in 'ABCTU'}
    for t in TIMES:
        vals=window(p,t)
        full,a,b,c=forms(p,t)
        use=departure(p,t,vals)&full
        for k,r in zip('ABCTU',(use&a,use&b,use&c,use,(reg==t)&full&vals[5]&(a|b|c))):
            z[k][r&(z[k]==0)]=t
    return z


def orders(p,h):
    out=install(p,dict(h,W=regular(p)),early)
    p.extra_fields.append(('initial','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['initial']=0 if k in 'WU' else h['T'][p.first+a['day'],a['j']]
    p.prepare=prepare
    return out


def rules(p):
    return orders(p,calendar(p))


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    for k in 'ABC':
        extra[k]['timing']=timing(p,b[k],b['T'],cfg)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]['U']
    return dict(required(k,s),other=min(*t['cash'],*t['scaled'])>0)
