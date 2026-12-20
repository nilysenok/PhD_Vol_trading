"""Reissue only after settlement, with no reset of the last purchase after an empty order."""
from dataclasses import replace
import numpy as np
from k12dev import M,cap
from book import FIELDS,SCENARIOS
from series04.longbook import EXTRA,fill
from .corridor import VARIABLE,choose,departure,install,preparation,coverage
from .select import FILES as BASE,early,changes

KEYS='ABCTU'
FILES=(*BASE,'verify_capacity.py','test_capacity.py')
PAIRS=[(k,'U',0.) for k in 'ABC']
GROUPS=[(k,) for k in KEYS]
MATCH=False


def rules(p):
    events=choose(p,dict(T=departure))['T']
    out=install(p,dict.fromkeys(KEYS,events),early,all_days=True)
    p.extra_fields.append(('previous','i4'))
    return out


def allowed(p,k,d,j,t,last):
    if last is None or k in 'TU':
        return True
    previous=int(last['day'])
    i=previous+p.first
    b=int(last['buy'])
    if k=='C':
        s=int(last['known_at'])%54
        old=p.market[i,s-9:s-3,3]
        current=p.market[p.first+d,t-9:t-3,3]
        return bool(old.max()<np.median(current) or old.min()>np.median(current)) if np.isfinite(current).all() else False
    if k=='A':
        limit=int(last['sell'])
        if d>previous+limit//54+1:
            return True
    else:
        limit=54*(d-previous)+t
    values=p.close[i:p.first+d+1,j].reshape(-1)[b:limit]
    return np.any(values>=last['center']) if k=='A' else np.any(values>last['roof'])


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    b,records={},{}
    for k,r in rules.items():
        events=r.signal[p.first:]
        code=np.zeros_like(events,np.int8)
        prior=np.full(events.shape,-1,np.int32)
        out=np.zeros(events.sum(),dtype=FIELDS+EXTRA+p.extra_fields)
        weight=np.ones_like(r.reference)
        wallet=[cfg.reserve]*M
        active={}
        last={}
        n=0
        for day,col in zip(*np.where(events)):
            d,j=int(day),int(col)
            slot=int(p.entries[k][p.first+d,j])
            old=last.get(j)
            if old is not None:
                prior[d,j]=old['day']
            if j in active:
                row=active[j]
                if row['release']>=d:
                    code[d,j]=2
                    continue
                wallet[j]+=int(active.pop(j)['net'])
            if not allowed(p,k,d,j,slot,old):
                code[d,j]=3
                continue
            code[d,j]=1
            a=out[n]
            n+=1
            a['day'],a['j'],a['previous']=d,j,prior[d,j]
            preparation(p,k,a,cfg,None)
            fill(p,a,replace(r,entry=slot),cfg,min(cfg.reserve,wallet[j]),cap(p,slot+cfg.delay,cfg.upper),weight,k)
            if a['q']:
                a['route']='market'
                last[j]=a
            a['release']=d+int(k=='T' or a['sell']>=54)
            active[j]=a
        records[k+'_reason']=code
        records[k+'_accepted']=code==1
        records[k+'_previous']=prior
        b[k]=out[:n]
    p.records=records
    if hasattr(p,'output'):
        name,=[k for k,s in SCENARIOS.items() if s==cfg]
        np.savez_compressed(p.output/('calendar_'+name+'.npz'),**records)
    return b


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        reason=p.records[k+'_reason']
        v=extra[k]=dict(orders=np.bincount(reason.ravel(),minlength=4))
        if k not in 'ABC':
            continue
        for ref in 'UT':
            t=v[ref]=changes(p,x,b[ref],cfg)
            t['cash']=[m.sum()/100 for m in np.split(arr[k]['net']-arr[ref]['net'],[p.split])]
        v['comparison']=v['U']['scaled']
        y=b['U']
        mask=(y['q']>0)&(reason[y['day'],y['j']]==3)
        v['declined']=[[(mask&m).sum(),y['net'][mask&m].sum()/100] for m in (y['day']<p.split,y['day']>=p.split)]
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(*t['comparison'],*t['T']['scaled'])>0,other=min(t['T']['cash'])>0)


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TU') and min(t['paired'])>=20 and min(v[0] for v in t['declined'])>=10
