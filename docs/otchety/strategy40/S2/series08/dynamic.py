"""One chronological queue per book. Cash cannot cross stocks or return on the sale date."""
from dataclasses import replace
import numpy as np
from k12dev import cap,M
from book import FIELDS,SCENARIOS
from series04.longbook import fill,EXTRA
from series07.orders import VARIABLE,submit,coverage
from series07.rules332 import source,block,evening,later
from series07.rules333 import changes
from .horizon import FILES as OLD

FILES=(*OLD,'dynamic.py','../series07/rules333.py')
PAIRS=list(zip('ABC','TUV',[0.]*3))
GROUPS=[(k,) for k in 'ABCTUVX']
MATCH=False
META=[('guard','f8'),('posted','i8'),('nday','i4'),('release','i4'),('sold_at','i4'),
      ('previous_at','i4'),('prev_release','i4'),('known_at','i4')]


def build(p,src,h,n,execute,release,keys='ABCTUVX'):
    p.n,p.entries,p.submit=n,dict.fromkeys(keys,h),submit
    p.execute,p.end=execute,release
    p.meta=META.copy()
    valid=np.isfinite(np.take_along_axis(p.close,(h-1)[:,:,None],2)[:,:,0])
    return {k:replace(src,anchor=np.full_like(src.anchor,224 if k=='X' else 440),
                      accept=src.signal&valid) for k in keys}


def setup(p,execute,release,keys='ABCTUVX'):
    return build(p,*source(p),block(p,evening(p)[2],5),execute,release,keys)


def calendar(shape):
    return dict(reason=np.zeros(shape,np.int8),accepted=np.zeros(shape,bool),
                previous=np.full(shape,-1,np.int32),last=np.full(shape,-1,np.int32),
                known_at=np.full(shape,-1,np.int32))


def run(p,k,r,cfg):
    stream=r.signal[p.first:]
    width=4 if k=='X' else 8
    cols=calendar(stream.shape)
    out=np.zeros(stream.sum(),dtype=FIELDS+EXTRA+p.meta)
    past={}
    wallets=[cfg.reserve]*M
    size=np.ones_like(r.shock)
    count=0
    for date,stock in zip(*np.where(stream)):
        d,j=int(date),int(stock)
        i=p.first+d
        slot=int(p.entries[k][i,j])
        known=cols['known_at'][d,j]=54*d+slot
        previous=past.get(j)
        why=1
        if previous is not None:
            cols['previous'][d,j]=previous['day']
            pending=previous['q'] and previous['sold_at']>=known
            limit=int(previous['day'])+width if pending else int(previous['release'])
            cols['last'][d,j]=limit
            if d<=limit:
                why=3 if pending else 4 if previous['q'] else 5
        if d+width>=len(stream):
            why=2
        cols['reason'][d,j]=why
        if why!=1:
            continue
        cols['accepted'][d,j]=True
        a=out[count]
        count+=1
        a['day'],a['j'],a['known_at']=d,j,known
        a['nday']=a['sold_at']=a['previous_at']=a['prev_release']=-1
        if previous is not None:
            assert previous['release']<d
            a['prev_release'],a['previous_at']=previous['release'],previous['sold_at']
            if previous['q']:
                assert d>int(previous['sold_at'])//54
                wallets[j]+=int(previous['net'])
        budget=min(cfg.reserve,wallets[j])
        if hasattr(p,'prepare'):
            p.prepare(p,k,a,cfg,out[:count-1])
        fill(p,a,replace(r,entry=slot),cfg,budget,cap(p,slot+cfg.delay,cfg.upper),size,k)
        if a['q']:
            assert a['buy']==slot+cfg.delay<45
            a['route']='market'
            a['sold_at']=54*d+int(a['sell'])
            if k!='X':
                t=later(p.n,i,j)
                if t>=0:
                    a['nday']=t-p.first
        a['release']=p.end(k,a)
        assert d<=a['release']<=d+width and int(a['sold_at'])//54<=a['release']
        past[j]=a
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


def effects(p,x,ref):
    totals=np.zeros((2,6,2),np.int64)
    for a in x[x['q']>0]:
        d,j=a['day'],a['j']
        why=ref['reason'][d,j]
        totals[int(d>=p.split),why]+=[1,a['net']]
    return [[[n,c/100] for n,c in part] for part in totals]


def detail(p,b,arr,cfg,pairs=PAIRS):
    extra={}
    for k,x in b.items():
        codes=p.calendars[k]['reason']
        extra[k]=dict(blocked=np.bincount(codes.ravel(),minlength=6),
                      unavailable=effects(p,b['X'],p.calendars[k]))
    for k,d,_ in pairs:
        x,y=b[k],b[d]
        z=extra[k]
        z.update(changes(p,x,y,cfg),extra=effects(p,x,p.calendars[d]),lost=effects(p,y,p.calendars[k]),
                 frequent=[m.sum()/100 for m in np.split(arr[k]['net']-arr['X']['net'],[p.split])])
        z['comparison']=z['scaled']
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(market=min(t['scaled'])>0,frequent=min(t['frequent'])>0,
                fresh=min(t['amount'][:,0])>0)


def enough(k,s,pairs=PAIRS):
    k,d,_=next(pair for pair in pairs if pair[0]==k)
    v=s['extra'][k]
    return coverage(s,'X'+d) and min(v['paired'])>=20 and min(v['flow'][:,0])>=10
