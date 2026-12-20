"""Chronological mandates, independent cash ledgers and actual ownership intervals."""
from dataclasses import replace
import numpy as np
from series06.rules292 import build
from series07.orders import submit,coverage,VARIABLE
from series04.longbook import block
from .rules403 import FILES as OLD,morning,calendar,schedule
from .rules401 import overlap
from .rules384 import timing
from .select import MATCH,changes
from .corridor import choose,departure,install

FILES=(*OLD,'rules403.py','join.py','verify_join.py','test_join.py','../series06/verify_mix.py')


def create(p,sources,indices,deadlines,span=4):
    d=np.arange(len(p.close))[:,None]-p.first
    end=np.broadcast_to(d+span,p.close.shape[:2])
    r=build(p,sources,indices,deadlines,dict.fromkeys(indices,end))
    p.market_only,p.submit,p.trigger=True,submit,{}
    p.extra_fields.extend([('posted','i8'),('guard','f8'),('known_at','i4'),('trigger_day','i4')])
    for k,index in indices.items():
        ok=np.isfinite(np.take_along_axis(p.close,(p.entries[k]-1)[:,:,None],2)[:,:,0])
        r[k]=replace(r[k],accept=r[k].signal&ok)
        p.trigger[k]=np.where(r[k].signal,d-(index==1),-1)
    origin=p.prepare
    def before(p,k,a,cfg,earlier):
        origin(p,k,a,cfg,earlier)
        i,j=p.first+a['day'],a['j']
        a['known_at']=int(a['day'])*54+p.entries[k][i,j]
        a['trigger_day']=p.trigger[k][i,j]
    p.prepare=before
    return r


def reduced(arr,k,y,split):
    def total(a,field):
        return np.array([s.sum() for s in np.split(arr[a][field],[split])])
    x,z=total(k,'exp'),total(y,'exp')
    return np.minimum(x,z)*(total(k,'net')/np.maximum(x,1e-14)-total(y,'net')/np.maximum(z,1e-14))/100


def describe(p,b,arr,cfg,pairs,refs):
    extra={}
    for k,d,_ in pairs:
        x=b[k]
        v=extra[k]={}
        for z in refs[k]:
            w=v[z]=changes(p,x,b[z],cfg)
            w.update(cash=[s.sum()/100 for s in np.split(arr[k]['net']-arr[z]['net'],[p.split])],
                     adjusted=reduced(arr,k,z,p.split),overlap=overlap(p,x,b[z]))
        v['comparison']=v[d]['scaled']
        v['pieces']={}
        for code in np.unique(x['origin']):
            y=x[(x['origin']==code)&(x['q']>0)]
            v['pieces'][str(code)]=[[a.sum(),y['net'][a].sum()/100] for a in
                                    (y['day']<p.split,y['day']>=p.split)]
    return extra


def accept(k,s,refs,baseline):
    v=s['base']['extra'][k]
    return dict(other=all(min(*v[t]['cash'],*v[t]['scaled'])>0 for t in refs[k]),
                loaded=min(v[baseline]['adjusted'])>0)
