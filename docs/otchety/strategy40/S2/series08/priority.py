"""One name, one order, then release on a subsequent session only."""
from dataclasses import replace
import numpy as np
from k12dev import cap,M
from book import FIELDS,SCENARIOS
from series04.longbook import fill,EXTRA
from series07.late import fall,strongest
from .dynamic import (build as initial,source,block,evening,later,changes,coverage,
                      META,VARIABLE,MATCH,FILES as OLD)

FILES=(*OLD,'priority.py','verify_priority.py','test_priority.py','../series07/late.py',
       '../series07/verify_late.py','../series07/evening.py','../series07/verify_evening.py',
       '../series05/rules230.py','../series05/rules224.py','../series07/rules315.py')
TAGS=[('source_day','i4'),('origin','i1')]


def build(p,src,h,n,late,keys,policy):
    r=initial(p,src,h,n,None,None,keys)
    p.policy=policy
    p.late,p.clock=late,h
    p.morning=np.zeros_like(n)
    p.morning[1:]=(p.close[1:,:,1]<p.close[1:,:,0])&(p.close[1:,:,1]<p.close[:-1,:,45])
    if hasattr(p,'output'):
        np.savez_compressed(p.output/'sources.npz',n=n[p.first:],late=late[p.first:],
                            morning=p.morning[p.first:])
    return r


def make(p,keys,policy):
    return build(p,*source(p),block(p,evening(p)[2],5),
                 block(p,strongest(p.close[:,:,45])&fall(p,49,51),4),keys,policy)


def previous(old,d,h):
    if old is None or old['release']<d:
        return 0
    if not old['q']:
        return 5
    return 3 if old['sold_at']>=54*d+h else 4


def run(p,k,rule,cfg):
    stream=rule.signal[p.first:]
    available=stream|p.late[p.first:]|p.morning[p.first:]
    shape=stream.shape
    cols=dict(reason=np.zeros(shape,np.int8),origin=np.zeros(shape,np.int8),
              entry=np.full(shape,2,np.int16),accept=np.zeros(shape,bool))
    out=np.zeros(available.sum(),dtype=FIELDS+EXTRA+META+TAGS)
    wallet=[cfg.reserve]*M
    slots=np.full_like(p.clock,2)
    p.entries[k]=slots
    allowed=np.zeros_like(rule.signal)
    weight=np.ones_like(rule.reference)
    past={}
    count=0
    for date,name in zip(*np.where(available)):
        d,j=int(date),int(name)
        i=p.first+d
        h=int(p.clock[i,j])
        x=bool(stream[d,j])
        old=past.get(j)
        blocked=previous(old,d,h)
        if blocked:
            if x:
                cols['reason'][d,j]=2 if d+p.policy.edge(k)>=len(stream) else blocked
            continue
        origin,code,src=p.policy.choose(p,k,d,j,x,old)
        cols['reason'][d,j]=code
        if not origin:
            continue
        slot={1:h,2:51,3:2}[origin]
        cols['entry'][d,j]=slots[i,j]=slot
        cols['origin'][d,j]=origin
        cols['accept'][d,j]=allowed[i,j]=np.isfinite(p.close[i,j,slot-1])
        a=out[count]
        count+=1
        a['day'],a['j'],a['origin'],a['source_day']=d,j,origin,src
        a['known_at']=54*d+slot
        a['nday']=a['sold_at']=a['prev_release']=a['previous_at']=-1
        if old is not None:
            assert old['release']<d and int(old['sold_at'])//54<d
            a['prev_release'],a['previous_at']=old['release'],old['sold_at']
            wallet[j]+=int(old['net'])
        def execute(p,key,i,j,o,q,cost,cfg,limit):
            due,release,nday=p.policy.term(p,key,d,j,origin,True)
            a['release'],a['nday']=release,nday
            return due
        p.execute=execute
        r=replace(rule,entry=slot,accept=allowed)
        fill(p,a,r,cfg,min(cfg.reserve,wallet[j]),cap(p,slot+cfg.delay,cfg.upper),weight,k)
        if a['q']:
            assert a['buy']==slot+cfg.delay
            a['sold_at']=54*d+int(a['sell'])
            a['route']='market'
        else:
            _,a['release'],a['nday']=p.policy.term(p,k,d,j,origin,False)
        assert d<int(a['release'])<len(stream) and int(a['sold_at'])//54<=a['release']
        past[j]=a
    cols['accepted']=cols['origin']>0
    return out[:count],cols


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    b={}
    p.calendars={}
    arrays={}
    for k,r in rules.items():
        b[k],m=run(p,k,r,cfg)
        p.calendars[k]=m
        arrays.update({k+'_'+key:z for key,z in m.items()})
    if hasattr(p,'output'):
        name,=[k for k,s in SCENARIOS.items() if s==cfg]
        np.savez_compressed(p.output/('calendar_'+name+'.npz'),**arrays)
    return b


def loss(p,reason,reference):
    result=np.zeros((2,8,2),np.int64)
    for x in reference[reference['q']>0]:
        d,j=x['day'],x['j']
        result[int(d>=p.split),reason[d,j]]+=[1,x['net']]
    return result/[1,100]


def detail(p,b,arr,cfg,pairs):
    z={}
    for k,x in b.items():
        counts=np.zeros((2,3,2),np.int64)
        for a in x[x['q']>0]:
            counts[int(a['day']>=p.split),a['origin']-1]+=[1,a['net']]
        z[k]=dict(pieces=counts/[1,100],omitted=loss(p,p.calendars[k]['reason'],b['X']))
    for k,h,_ in pairs:
        t=z[k]
        t.update(changes(p,b[k],b[h],cfg),frequent=[v.sum()/100 for v in
                 np.split(arr[k]['net']-arr['X']['net'],[p.split])])
        t['comparison']=t['scaled']
    return z


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['comparison'])>0,frequent=min(t['frequent'])>0)
