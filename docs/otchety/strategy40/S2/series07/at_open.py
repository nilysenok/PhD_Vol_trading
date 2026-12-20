"""Variable preassigned entries for nonoverlapping sessions and variable morning entries."""
from dataclasses import replace
import numpy as np
from k12dev import TEMP,sha,write,cap,M
from book import FIELDS,SCENARIOS
from performance import metrics,contrast,judge
from series02.reference import read
from series04.runner import parts,decide
from series04.longbook import EXTRA,fill


def calculate(p,module,output,n):
    rules=module.rules(p)
    pairs=module.PAIRS
    fields={}
    for k,r in rules.items():
        if hasattr(p,'origin'):
            fields[k+'origin']=p.origin[k][p.first:]
            fields[k+'release']=p.release[k][p.first:]
        if hasattr(p,'episode'):
            fields[k+'episode']=p.episode[k][p.first:]
        if hasattr(p,"trigger"):
            fields[k+"trigger_day"]=p.trigger[k][p.first:]
        fields[k+"entry"]=p.entries[k][p.first:]
        for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
            fields[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
    np.savez_compressed(output/'signals.npz',days=p.days.values,rf=p.rf,**fields)
    scenarios={}
    for name,cfg in SCENARIOS.items():
        b=getattr(module,'trade',mixed)(p,rules,cfg,module.GROUPS)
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
    if len(groups)>1:
        assert sorted(k for group in groups for k in group)==sorted(rules)
        out={}
        for group in groups:
            out.update(mixed(p,{k:rules[k] for k in group},cfg,[group]))
        return out
    group,=groups
    assert sorted(group)==sorted(rules)
    books,schedule={},{}
    for k,r in rules.items():
        days,js=np.nonzero(r.signal[p.first:])
        assert r.side==1 and r.exit=='multi' and r.budget=='past' and r.weight==1
        b=np.zeros(len(days),dtype=FIELDS+EXTRA+getattr(p,"extra_fields",[]))
        b['day'],b['j']=days,js
        books[k]=b
        for row in b:
            schedule.setdefault((row['day'],row['j']),[]).append((k,row))
    weights=np.ones_like(next(iter(rules.values())).reference)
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
            assert 1<=slot<=52-cfg.delay
            rule=replace(rules[k],entry=slot)
            turn=cap(p,slot+cfg.delay,cfg.upper)
            if hasattr(p,'peer'):
                peer=p.peer[k,d+p.first,j]
                for h in group:
                    old=blocked.get((h,peer))
                    gain=old[1] if old and old[0]<d else 0
                    money=min(money,wallets[h][peer]+gain)
            if hasattr(p,'prepare'):
                if getattr(p,'training',False):
                    old=books['D']
                    past=old[(old['q']>0)&(old['day']+old['sell']//54<d)]
                else:
                    past=books[k][books[k]['day']<d]
                p.prepare(p,k,row,cfg,past)
            fill(p,row,rule,cfg,money,turn,weights,k)
            if hasattr(p,'secondary'):
                slot=p.secondary(p,k,row,rule,cfg,money,weights)
            if hasattr(p,'carry_order') and p.carry_order(k,row):
                assert row['q']==0 and row['sell']==-1 and row['posted']>0
                slot+=1
                turn=cap(p,slot+cfg.delay,cfg.upper)
                fill(p,row,replace(rule,entry=slot),cfg,money,turn,weights,k)
            if row['q'] and hasattr(p,'order_type'):
                row['route']=p.order_type(k,row)
            if row['q'] and getattr(p,'market_only',False):
                row['route']='market'
            if row['q']:
                assert row['buy']==slot+cfg.delay and row['sell']>row['buy']
                blocked[k,j]=(d+row['sell']//54,int(row['net']))
    return books
