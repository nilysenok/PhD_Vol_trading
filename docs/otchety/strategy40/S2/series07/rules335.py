"""One evening decision cannot include a later shock on the same day."""
from dataclasses import replace
import numpy as np
from series04.longbook import block
from series04.rules178 import recovery
from series06.rules292 import build
from .late import fall,create,VARIABLE,MATCH,coverage
from .orders import submit
from .rules333 import changes,FILES as OLD

FILES=(*OLD,'rules333.py')
PAIRS=[(k,'U',0.) for k in 'ABC']
GROUPS=[tuple('AB'),tuple('CU'),('T',)]


def calendars(p,h,u):
    choices=dict(T=h.astype(int),U=2*u,C=2*u)
    due=dict(T=np.where(h,62,224),U=np.full(h.shape,224),C=np.where(h&u,62,224))
    endpoint=np.arange(len(h))[:,None]-p.first
    release=dict(T=endpoint+1,U=endpoint+4,C=endpoint+4)
    for k in 'AB':
        index=choices[k]=np.zeros_like(h,int)
        stop=due[k]=np.full_like(index,224)
        last=release[k]=np.full_like(index,-1)
        for j in range(h.shape[1]):
            free=p.first
            for i in np.flatnonzero(h[:,j]|u[:,j]):
                if i<free:
                    continue
                d=i-p.first
                if h[i,j]:
                    index[i,j],stop[i,j],last[i,j]=1,62,d+1
                    if k=='B' and u[i,j]:
                        index[i+2,j],stop[i+2,j]=3,116
                        last[i,j]=last[i+2,j]=d+4
                else:
                    index[i,j],last[i,j]=2,d+4
                free=last[i,j]+1+p.first
    return choices,due,release


def prepare(p,k,r,cfg,earlier):
    d,j=int(r['day']),r['j']
    flag=p.origin[k][p.first+d,j]
    r['origin'],r['release']=flag,p.release[k][p.first+d,j]
    r['episode']=d-2 if flag==3 else d
    r['effective']=1
    if flag==3:
        first,=earlier[(earlier['day']==d-2)&(earlier['j']==j)]
        r['effective']=int(first['q']>0 and first['sell']//54==1)


def install(p,src,cal):
    r=build(p,src,*cal)
    for k,t in r.items():
        h=p.entries[k][:,:,None]-1
        exists=np.isfinite(np.take_along_axis(p.close,h,2)[:,:,0])
        r[k]=replace(t,accept=t.signal&exists)
    p.market_only,p.submit=True,submit
    p.extra_fields.extend([('episode','i4'),('effective','f8'),('posted','i8'),('guard','f8')])
    p.adjust,p.prepare=True,prepare
    return r


def rules(p):
    first=recovery(p)
    late=create(p,dict(U=fall(p,49,51)),51)['U']
    h=block(p,first.signal,1)
    src={1:(late,46),2:(late,51),3:(late,51)}
    src[1]=replace(late,reference=first.reference,shock=first.shock,scale=first.scale),46
    return install(p,src,calendars(p,h,late.signal))


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        valid=x['q']>0
        z=extra[k]=dict(counts=[(valid&(x['origin']==h)).sum() for h in (1,2,3)],
                pieces=[x['net'][x['origin']==h].sum()/100 for h in (1,2,3)])
        if k not in 'ABC':
            continue
        action=valid&((x['origin']==(1 if k=='A' else 3)) if k!='C' else (x['sell']//54==1))
        z['actions']=[(action&m).sum() for m in (x['day']<p.split,x['day']>=p.split)]
        for r in ('TUA' if k=='B' else 'TU'):
            z[r]=changes(p,x,b[r],cfg)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    def up(r):
        return min(a+b-c for a,b,c in t[r]['amount'])>0
    return dict(relative=all(min(t[r]['scaled'])>0 for r in 'TU'),
                cash=all(up(r) for r in 'TU'),prior=k!='B' or up('A'))


def power(k,s):
    return coverage(s,'TU') and min(s['extra'][k]['actions'])>=10
