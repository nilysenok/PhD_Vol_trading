"""Advance the sale while keeping all morning information out of the buy."""
from dataclasses import replace
import numpy as np
from .night import events,starts,order,info
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    z,s,e=events(p)[1]
    d=replace(order(p,z,s,starts(p,e)),exit='morning')
    last=np.take_along_axis(p.close,53-p.present[:,:,::-1].argmax(axis=2)[:,:,None],axis=2)[:,:,0]
    g,f=[np.roll(p.close[:,:,i],-1,axis=0) for i in [0,1]]
    g[-1]=f[-1]=np.nan
    p.requests=dict(A=np.zeros_like(z),B=np.where(g>last,1,8),
                    C=np.where(f<g,2,8),D=np.full_like(z,8))
    return {k:replace(d,anchor=a) for k,a in p.requests.items()}


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        for field in ('day','j','buy','debit','o','q'):
            assert np.array_equal(x[field],y[field])
        h=x[x['q']>0]
        due=p.requests[k][h['day']+p.first,h['j']]
        wanted=np.where(due==0,1,np.minimum(8,due+cfg.delay))
        changed=x[x['sell']!=y['sell']]
        extra[k]=dict(**info(p,x),early=(due<8).sum(),miss=(h['sell']>54+wanted).sum(),
                      changes=[(changed['day']<p.split).sum(),(changed['day']>=p.split).sum()])
    return extra
