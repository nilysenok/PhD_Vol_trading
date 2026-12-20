"""Tomorrow's observations may accelerate the sale only."""
from dataclasses import replace
import numpy as np
from .rules159 import signal,FILES as HISTORY
from .rules140 import detail2 as exits,PAIRS,GROUPS
from .night import order,info
from series02.daily import lag
FILES=(*HISTORY,'rules159.py','rules140.py')


def rules(p):
    z,s,e=signal(p)
    r=replace(order(p,z,s,e),exit='morning')
    last=np.take_along_axis(p.close,53-p.present[:,:,::-1].argmax(axis=2)[:,:,None],axis=2)[:,:,0]
    g,f=[np.roll(p.close[:,:,i],-1,axis=0) for i in [0,1]]
    g[-1]=f[-1]=np.nan
    p.requests=dict(A=np.where(g<last,1,8),B=np.where(f<g,8,2),
                    C=np.where(g>=lag(r.reference),1,8),D=np.full_like(z,8))
    return {k:replace(r,anchor=a) for k,a in p.requests.items()}


def detail2(p,b,arr,cfg):
    extra=exits(p,b,arr,cfg)
    ref=info(p,b['D'])
    for k,v in extra.items():
        assert v['first']==ref['first'] and v['overnight']==ref['overnight']
        v.update(control=ref['after'])
    return extra


def power(k,s):
    return min(s['extra'][k]['changes'])>=10
