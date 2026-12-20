"""First loss of the range in the panel. Count distinct earlier names."""
import numpy as np
from .corridor import departure,install,preparation,regular,TIMES,window
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES as BASE,early,detail as describe,power,checks

FILES=(*BASE,'verify_impulse.py','test_impulse.py')


def calendar(p):
    z={k:np.zeros(p.present.shape[:2],int) for k in 'ABCT'}
    lead=np.full(z['T'].shape,np.nan)
    reset=np.zeros(len(lead),bool)
    for t in TIMES:
        values=window(p,t)
        fresh=departure(p,t,values)&(z['T']==0)
        n=(z['T']>0).sum(1)
        single=fresh&((n==0)&(fresh.sum(1)==1))[:,None]
        lead[single]=values[1][single]
        z['A'][single]=t
        z['B'][fresh&(n>=2)[:,None]]=t
        z['C'][fresh&(reset&~z['C'].any(1))[:,None]]=t
        z['T'][fresh]=t
        if t<43:
            reset|=(p.close[:,:,t:t+3]>=lead[:,:,None]).any((1,2))
    return z


def rules(p):
    h=calendar(p)
    out=install(p,dict(h,W=regular(p)),early)
    p.extra_fields.append(('initial','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['initial']=0 if k=='W' else h['T'][p.first+a['day'],a['j']]
    p.prepare=prepare
    return out


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    for k in 'ABCT':
        x=b[k][b[k]['q']>0]
        d=x['day']
        shared=np.bincount(d)[d]>1
        z=[]
        for side in (d<p.split,d>=p.split):
            hit=shared&side
            z.append([len(np.unique(d[hit])),hit.sum(),x['net'][hit].sum()/100])
        extra[k]['wave']=z
    return extra
