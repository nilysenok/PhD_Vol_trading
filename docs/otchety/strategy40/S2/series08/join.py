"""One wallet, chronological rights and an independent shorter replay per strategy."""
from dataclasses import replace
import numpy as np
from k12dev import cap,M
from book import FIELDS,SCENARIOS
from series04.longbook import fill,EXTRA
from .priority import (make,changes,coverage,block,previous,META,TAGS,VARIABLE,MATCH,FILES as OLD)
from .rules375 import FILES as MORNING

FILES=(*OLD,*MORNING,'join.py','verify_join.py','test_join.py','../rules81.py',
       '../series04/verify_path.py')
COPIES=dict(zip('HIJ','ABC'))


def setup(p,keys,policy):
    rules=make(p,keys,policy)
    f=p.first
    p.rights_m=(np.roll(p.n,1,0)&(p.close[:,:,1]<p.close[:,:,0]))[f:]
    p.rights_d=block(p,rules['A'].signal,8)[f:]
    p.rights_l=(np.roll(p.rights_d,4,0)&(p.close[f:,:,1]<np.roll(rules['A'].reference[f:],4,0)))
    p.rights_l[:4]=False
    if hasattr(p,'output'):
        np.savez_compressed(p.output/'rights.npz',M=p.rights_m,D=p.rights_d,L=p.rights_l)
    return rules


def run(p,k,rule,cfg,mirror=None):
    f=p.first
    stream=rule.signal[f:]
    allowed=np.zeros_like(rule.signal)
    weight=np.ones_like(rule.reference)
    slots=p.entries[k]=np.full_like(p.clock,2)
    cols=dict(reason=np.zeros(stream.shape,np.int8),origin=np.zeros(stream.shape,np.int8),
              entry=slots[f:],accept=allowed[f:],neighbors=np.zeros_like(stream),
              accepted=np.zeros_like(stream))
    candidates=p.policy.stream(p,k,stream) if mirror is None else mirror[1]['accepted']
    out=np.zeros(candidates.sum(),dtype=FIELDS+EXTRA+META+TAGS)
    wallet=[cfg.reserve]*M
    past={}
    count=0
    for date,name in zip(*np.where(candidates)):
        d,j=int(date),int(name)
        i=f+d
        old=past.get(j)
        if mirror is None:
            action=p.policy.arrive(p,k,d,j,bool(stream[d,j]),int(p.clock[i,j]))
            if action is None:
                cols['reason'][d,j]=2
                continue
            origin,h,src,maximum=action
            reason=previous(old,d,h)
            if reason:
                cols['reason'][d,j]=reason
                continue
        else:
            main=mirror[0][count]
            assert (main['day'],main['j'])==(d,j)
            origin,h,src=main['origin'],int(mirror[1]['entry'][d,j]),main['source_day']
            maximum=int(main['release'])-d
        slots[i,j]=h
        cols['accepted'][d,j]=True
        cols['reason'][d,j]=1
        cols['origin'][d,j]=origin
        allowed[i,j]=np.isfinite(p.close[i,j,h-1])
        a=out[count]
        count+=1
        a['day'],a['j'],a['origin'],a['source_day']=d,j,origin,src
        a['known_at']=d*54+h
        a['previous_at']=a['prev_release']=a['sold_at']=a['nday']=-1
        a['release']=d+maximum
        if old is not None:
            assert old['release']<d and old['sold_at']<d*54
            wallet[j]+=int(old['net'])
            a['prev_release'],a['previous_at']=old['release'],old['sold_at']
        def execute(p,key,i,j,o,q,cfg_cost,cfg,limit):
            if mirror is not None:
                return p.policy.short(origin)*54+8
            length,mark=p.policy.term(p,key,d,j,origin,maximum,cols['neighbors'][d,j])
            assert 0<length<=maximum
            a['release'],a['nday']=d+length,mark
            return length*54+8
        p.execute=execute
        fill(p,a,replace(rule,entry=h,accept=allowed),cfg,min(cfg.reserve,wallet[j]),
             cap(p,h+cfg.delay,cfg.upper),weight,k)
        if a['q']:
            a['sold_at']=54*d+int(a['sell'])
            a['route']='market'
            for peer in p.policy.peers(j):
                cols['neighbors'][d+1:int(a['sold_at'])//54+1,peer]=True
        assert d<int(a['release'])<len(stream) and int(a['sold_at'])//54<=a['release']
        past[j]=a
    return out[:count],cols


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    b={}
    p.calendars={}
    arrays={}
    for k,r in rules.items():
        ref=COPIES.get(k)
        other=None if ref is None else (b[ref],p.calendars[ref])
        b[k],m=run(p,k,r,cfg,other)
        p.calendars[k]=m
        arrays.update({k+'_'+key:z for key,z in m.items()})
    if hasattr(p,'output'):
        name,=[k for k,s in SCENARIOS.items() if s==cfg]
        np.savez_compressed(p.output/('calendar_'+name+'.npz'),**arrays)
    return b


def detail(p,b,arr,cfg,pairs,secondary):
    z={}
    for k,x in b.items():
        pieces=np.zeros((2,4,3),np.int64)
        for a in x[x['q']>0]:
            pieces[int(a['day']>=p.split),a['origin']-1]+=[1,a['net'],a['sell']//54]
        z[k]=dict(pieces=pieces/[1,100,1])
    for k,ref,_ in pairs:
        t=z[k]
        for h in ref+secondary[k]:
            if k==h:
                continue
            v=changes(p,b[k],b[h],cfg)
            v['money']=[a.sum()/100 for a in np.split(arr[k]['net']-arr[h]['net'],[p.split])]
            t[h]=v
        t['comparison']=t[ref]['scaled']
        alt,=[h for h,r in COPIES.items() if k==r]
        actions=np.zeros((2,4),int)
        assert len(b[k])==len(b[alt])
        for a,y in zip(b[k],b[alt]):
            assert (a['day'],a['j'],a['buy'])==(y['day'],y['j'],y['buy'])
            if a['q'] and y['q'] and a['sell']>y['sell']:
                actions[int(a['day']>=p.split),a['origin']-1]+=1
        t['actions']=actions
    return z
