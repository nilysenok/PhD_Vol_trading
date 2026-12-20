"""One chronological choice per stock and session."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from series04.longbook import block
from series04.rules180 import scale,normalized
from .rules258 import source,FILES as MORNING
from .rules267 import detail as compare,spans
from .rules268 import conditions,choose,MATCH,VARIABLE,SLOTS,FILES as OLD
FILES=(*OLD,*MORNING,'rules268.py','rules258.py')
GROUPS=[tuple('ABCDT')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def tag(p,key,row,cfg,earlier):
    i,j=int(row['day'])+p.first,row['j']
    row['origin']=p.origin[key][i,j]
    row['release']=p.release[key][i,j]


def sources(p):
    morning=source(p)[0]
    z,s,_,cases=conditions(p)
    p.entries={}
    day=choose(p,'T',z,s,cases[0])
    p.intraday=p.entries['T']
    p.late_hit=(cases[0]&(SLOTS>=28)).any(2)
    return {1:(morning,2),2:(day,p.intraday)}


def merge(p,first,later):
    active=block(p,first|later,4)
    return np.where(active,1+~first,0).astype(np.int8)


def build(p,src,choices,due=None,releases=None):
    p.extra_fields=[('origin','i1'),('release','i4')]
    p.prepare=tag
    p.entries,p.origin,p.release={},{},{}
    out={}
    for k,index in choices.items():
        signal=index>0
        p.origin[k]=index.astype(np.int8)
        entry=p.entries[k]=np.full(signal.shape,2)
        vals={name:np.full(signal.shape,np.nan) for name in ('reference','shock','scale')}
        for flag,(r,t) in src.items():
            mask=index==flag
            entry[mask]=np.broadcast_to(t,signal.shape)[mask]
            for name in vals:
                vals[name][mask]=getattr(r,name)[mask]
        days=np.arange(len(index))[:,None]-p.first
        anchor=due[k] if due is not None else np.full(signal.shape,224)
        last=releases[k] if releases is not None else days+anchor//54
        p.release[k]=np.where(signal,last,-1)
        out[k]=replace(src[1][0],signal=signal,accept=signal,anchor=anchor,**vals)
    return out


def rules(p):
    src=sources(p)
    d,t=src[1][0].signal,src[2][0].signal
    liquid=cap(p,2)>=10_000_000/17/.1
    late=np.roll(p.late_hit,1,0)
    return build(p,src,dict(A=merge(p,d,t),B=merge(p,d&liquid,t),C=merge(p,d&~late,t),D=d,T=2*t))


def contrast(p,x,y):
    def group(rows):
        return {(r['day'],r['j'],r['buy']):r for r in rows if r['q']}
    left,right=group(x),group(y)
    added=left.keys()-right.keys()
    missed=right.keys()-left.keys()
    common=left.keys()&right.keys()
    delta=0
    for v in common:
        a,b=left[v],right[v]
        assert a['q']==b['q'] and a['o']==b['o']
        if a['sell']==b['sell']:
            assert a['net']==b['net']
        delta+=int(a['net']-b['net'])
    plus=sum(int(left[v]['net']) for v in added)
    minus=sum(int(right[v]['net']) for v in missed)
    assert plus-minus+delta==x['net'].sum()-y['net'].sum()
    start,end=spans(p,x[x['q']>0])
    b,z=spans(p,y[y['q']>0])
    return dict(added=[sum(v[0]<p.split for v in added),sum(v[0]>=p.split for v in added)],
                plus=plus/100,missed=len(missed),minus=minus/100,delta=delta/100,
                together=(np.minimum(end,z)>np.maximum(start,b)).sum(),
                scaled=normalized(scale(p,x),scale(p,y)))


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    for k,x in b.items():
        valid=x['q']>0
        assert np.all(x['day'][valid]+x['sell'][valid]//54<=x['release'][valid])
        extra[k].update(counts=[(valid&(x['origin']==h)).sum() for h in range(1,5)],
                        pieces=[x['net'][x['origin']==h].sum()/100 for h in range(1,5)])
        if k in 'ABC':
            extra[k].update(left=contrast(p,x,b['D']),right=contrast(p,x,b['T']))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,other=min(t['right']['scaled'])>0,
                net=min(a-b for a,b in zip(s['base']['arms'][k]['halves'],s['base']['arms']['T']['halves']))>0)


def coverage(s,keys):
    for h in keys:
        v=s['extra'][h]
        if min(v['indices'])<20 or v['missing']>.05*v['count']:
            return False
    return True


def power(k,s):
    return coverage(s,'DT') and min(s['extra'][k]['left']['added'])>=10
