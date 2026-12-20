"""Variable preassigned entries for a common list of six-session reservations."""
from dataclasses import replace
import numpy as np
from k12dev import TEMP,sha,write,cap,M
from book import FIELDS,SCENARIOS
from performance import metrics,contrast,judge
from series02.reference import read
from series04.runner import parts,decide
from series04.longbook import EXTRA,fill


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    days,js=np.nonzero(rules['D'].signal[p.first:])
    books={}
    for k,r in rules.items():
        assert np.array_equal(r.signal,rules['D'].signal)
        assert r.side==1 and r.exit=='multi' and r.budget=='past' and r.weight==1
        b=np.zeros(len(days),dtype=FIELDS+EXTRA+getattr(p,'extra_fields',[]))
        b['day'],b['j']=days,js
        books[k]=b
    assert sorted(k for g in groups for k in g)==sorted(rules)
    weights=np.ones_like(rules['D'].reference)
    for group in groups:
        wallets={k:[cfg.reserve]*M for k in group}
        last=np.full(M,-7)
        pending={k:[0]*M for k in group}
        for z,(day,j) in enumerate(zip(days,js)):
            assert day>last[j]
            for k in group:
                wallets[k][j]+=pending[k][j]
            money=min(cfg.reserve,*(a[j] for a in wallets.values()))
            for k in group:
                row=books[k][z]
                entry=int(p.entries[k][day+p.first,j])
                assert 2<=entry<=52-cfg.delay
                turn=cap(p,entry+cfg.delay,cfg.upper)
                rule=replace(rules[k],entry=entry)
                fill(p,row,rule,cfg,money,turn,weights,k)
                if hasattr(p,'retry') and p.retry(p,k,row,cfg):
                    assert row['q']==0 and row['sell']==-1
                    assert row['retry']>row['cancelled']>row['buy']
                    entry=int(row['retry'])-cfg.delay
                    turn=cap(p,entry+cfg.delay,cfg.upper)
                    fill(p,row,replace(rule,entry=entry),cfg,money,turn,weights,k)
                if row['q'] and hasattr(p,'order_type'):
                    row['route']=p.order_type(k,row)
                assert row['buy']==entry+cfg.delay
                assert not row['q'] or row['sell']//54==4
                pending[k][j]=int(row['net'])
            last[j]=day+4
    return books


def calculate(p,module,output,n):
    rules=module.rules(p)
    pairs=module.PAIRS
    fields={}
    for k,r in rules.items():
        fields[k+"entry"]=p.entries[k][p.first:]
        for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
            fields[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
    np.savez_compressed(output/'signals.npz',days=p.days.values,rf=p.rf,**fields)
    scenarios={}
    for name,cfg in SCENARIOS.items():
        b=(mixed if getattr(p,"mixed",False) else trade)(p,rules,cfg,module.GROUPS)
        np.savez_compressed(output/(name+'.npz'),**b)
        a,m={},{}
        for k,row in b.items():
            a[k],m[k]=metrics(p,rules[k],row,cfg)
            a[k]['missed_deadline']=((row['q']>0)&(row['sell']>row['due'])).sum()
        if name=='base':
            baseline=m
        t={k:contrast(p,m[k],m[d],cfg,offset,name=='base') for k,d,offset in pairs}
        scenarios[name]=dict(arms=a,tests=t,extra=parts(p,b,m,module,cfg))
    judge(scenarios,pairs,n)
    spec={k:[u.entry,u.end,u.exit,u.budget] for k,u in rules.items()}
    result=dict(number=n,spec=spec,groups=module.GROUPS,pairs=pairs,scenarios=scenarios)
    decide(result,module)
    live,ref=read(p.days)
    result['reference_sha']=sha(TEMP/'calendar02a'/'reference.npz')
    result['attribution']={}
    for k,row in baseline.items():
        active=row['active'].any(1)
        net=row['net'].sum(1)
        common=active&live
        own=active&~live
        result['attribution'][k]=dict(dates=common.sum(),net=net[common].sum()/100,bi=ref[common].sum(),
             additional=own.sum(),outside=net[own].sum()/100,bi_only=ref[live&~active].sum(),
             empty=(~active&~live).sum())
    write(output/'summary.json',result)
    print(result['decision'])
    for k,t in scenarios['base']['tests'].items():
        print(k,t['different'],[a for a,v in t['checks'].items() if not v])


def mixed(p,rules,cfg,groups):
    p.scenario=cfg
    group,=groups
    assert sorted(group)==sorted(rules)
    books,schedule={},{}
    for k,r in rules.items():
        days,js=np.nonzero(r.signal[p.first:])
        assert r.side==1 and r.exit=='multi' and r.budget=='past' and r.weight==1
        b=np.zeros(len(days),dtype=FIELDS+EXTRA)
        b['day'],b['j']=days,js
        books[k]=b
        for row in b:
            schedule.setdefault((row['day'],row['j']),[]).append((k,row))
    weights=np.ones_like(rules['D'].reference)
    wallets={k:[cfg.reserve]*M for k in group}
    blocked={}
    for (d,j),jobs in sorted(schedule.items()):
        for k in group:
            if (k,j) in blocked and blocked[k,j][0]<d:
                wallets[k][j]+=blocked.pop((k,j))[1]
        money=min(cfg.reserve,*(a[j] for a in wallets.values()))
        for k,row in jobs:
            assert (k,j) not in blocked
            slot=int(p.entries[k][d+p.first,j])
            assert slot in (2,46)
            rule=replace(rules[k],entry=slot)
            turn=cap(p,slot+cfg.delay,cfg.upper)
            p.fallback=k=="C" and slot==2
            fill(p,row,rule,cfg,money,turn,weights,k)
            if row['q']:
                assert row['buy']==slot+cfg.delay and row['sell']>row['buy']
                blocked[k,j]=(d+row['sell']//54,int(row['net']))
    return books
