"""An actual rejected morning order is distinguishable from a missing opportunity."""
import numpy as np
from series07.at_open import mixed
from .join import create,describe,block,coverage,VARIABLE,MATCH
from .streams import build,FILES

KEYS='ABCTUVW'
PAIRS=list(zip('ABC','TUV',[0.]*3))
GROUPS=[(k,) for k in KEYS]
REFS=dict(A='TWV',B='UWT',C='VWU')


def available(k,d,j,latest,yesterday):
    if k=='A':
        return (d,j) not in latest['held']
    if k=='B':
        return (d-1,j) in latest['failed']
    return yesterday and (d,j) not in latest['day']


def rules(p):
    src,late=build(p)
    flag={n:n*block(p,src[n][1]>0,4) for n in (2,5,7)}
    flag[6]=6*block(p,late,4)
    indices={k:flag[n] for k,n in zip(KEYS,[2,5,6,2,5,6,7])}
    due={k:np.where(v==6,224,62) for k,v in indices.items()}
    out=create(p,src,indices,due)
    t=src[5][1]
    ix=np.maximum(t[:,:,None]-np.arange(9,3,-1),0)
    p.confirm=(t>0)&(p.close[:,:,50]<np.take_along_axis(p.close,ix,axis=2).min(2))
    p.adjust=True
    p.extra_fields.append(('effective','i1'))
    prep=p.prepare
    def before(p,k,a,cfg,earlier):
        prep(p,k,a,cfg,earlier)
        d,j=int(a['day']),int(a['j'])
        a['effective']=1 if k not in 'ABC' else available(k,d,j,p.latest,p.confirm[p.first+d,j])
    p.prepare=before
    return out


def trade(p,rules,cfg,groups):
    b=mixed(p,{k:rules[k] for k in 'TUVW'},cfg,groups[3:])
    held={(int(a['day'])+n,a['j']) for a in b['V'] if a['q'] for n in range(1,1+int(a['sell'])//54)}
    failed={(a['day'],a['j']) for a in b['T'] if a['posted'] and a['status'] in ('guard','no_open')}
    busy={(int(a['day'])+n,a['j']) for a in b['U'] for n in range(0 if a['q'] else 1,5)}
    p.latest=dict(held=held,failed=failed,day=busy)
    b.update(mixed(p,{k:rules[k] for k in 'ABC'},cfg,groups[:3]))
    return b


def detail(p,b,arr,cfg):
    return describe(p,b,arr,cfg,PAIRS,REFS)


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(other=min(*t['comparison'],*t['W']['cash'],*t['W']['scaled'])>0,
                alone=min(t[REFS[k][-1]]['overlap'][:,4])>0)


def power(k,s):
    t=s['extra'][k]
    return coverage(s,KEYS) and min(t['paired'])>=20 and min(t[REFS[k][0]]['flow'][:,2])>=10
