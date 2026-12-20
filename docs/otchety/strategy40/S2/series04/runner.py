"""One auditable development run or an independent replay of its saved books."""
import sys
import json
from importlib import import_module
from decimal import Decimal
import numpy as np
from k12dev import HERE,TEMP,NAMES,attempt,panel,sha,write
from market import index
from rules65 import read as events
from series02.reference import read
from performance import metrics,contrast,judge,holm
from book import SCENARIOS,cents
from .longbook import trade

FOLDER=HERE/'series04'


def sources(n,module):
    return [f'CARD{n}.md','ANALYSIS.md','runner.py','longbook.py','verify.py','verify_path.py','verify_more.py','verify_end.py','test_holds.py','test_end.py',
            f'rules{n}.py','../series03/PROTOCOL.md','../series02/PROTOCOL.md','../PROTOCOL.md',
            '../series02/reference.py','../series02/verify.py','../series02/daily.py','../series03/night.py',
            '../series03/verify.py','../series03/verify_orders.py','../book.py','../rules65.py','../rules76.py',
            '../performance.py','../market.py','../audit.py','../check_signals.py','../publish_s2.py',
            *getattr(module,'FILES',())]


def rights(p):
    schedule={}
    for v in events().itertuples():
        i=p.calendar.searchsorted(v.last_cum_date,side='right')
        key=i,NAMES.index(v.ticker)
        schedule[key]=schedule.get(key,Decimal(0))+Decimal(str(v.dps_rub))
    return schedule


def info(p,b):
    h=b[b['q']>0]
    i,j=h['day']+p.first,h['j']
    length=h['sell']//54
    entry=p.market[i,h['buy'],0]
    exit_price=p.market[i+length,h['sell']%54,0]
    if 'trim_q' in h.dtype.names:
        m=h['trim_q']>0
        stamp=h['trim_sell'][m]
        earlier=p.market[i[m]+stamp//54,stamp%54,0]
        exit_price[m]+=(earlier-exit_price[m])*h['trim_q'][m]/h['q'][m]
    resid=h['net']-h['debit']*(exit_price/entry-1)
    actual=np.isfinite(resid)
    value=np.full((len(p.days),len(NAMES)),np.nan)
    value[h['day'],j]=resid
    mask=[h['day']<p.split,h['day']>=p.split]
    cash=np.zeros(len(p.days))
    claims=gap=issues=0
    for r in h:
        d,m,q=int(r['day']),int(r['j']),int(r['q'])
        t=d+p.first
        trim=int(r['trim_q']) if 'trim_q' in h.dtype.names else 0
        for a in range(1,1+int(r['sell'])//54):
            if trim and a==1+r['trim_sell']//54:
                q-=trim
            cash[d+a]+=r['debit']/100*q/int(r['q'])
            claims+=cents(p.rights.get((t+a,m),Decimal(0))*q)
            first=p.open[t+a,m,p.present[t+a,m]][0]
            gap+=cents((Decimal(str(first))-Decimal(str(r['marks'][a-1])))*q)
        issues+=int(q%p.daily[t+r['sell']//54,m]!=0 or
                    (trim and trim%p.daily[t+r['trim_sell']//54,m]!=0))
    return dict(count=len(h),halves=[len(np.unique(h['day'][m])) for m in mask],
                missing=(~actual).sum(),indices=[(actual&m).sum() for m in mask],
                market=[np.nansum(resid[m])/100 for m in mask],peak=cash.max(),
                interest=(cash*p.rf).sum(),claims=claims/100,issues=issues,
                gap=gap/100,nights=length.sum(),first=(h['net']-h['next_net']).sum()/100,
                hist={str(k):int((length==k).sum()) for k in np.unique(length)}),value


def parts(p,books,arr,module,cfg):
    extra,market={},{}
    for k,b in books.items():
        extra[k],market[k]=info(p,b)
    for k,d,_ in module.PAIRS:
        a,c=arr[k]['debit'],arr[d]['debit']
        w=np.minimum(a,c)
        both=(w>0)&np.isfinite(market[k]+market[d])
        diff=np.where(both,w*(market[k]/a.clip(min=1)-market[d]/c.clip(min=1)),0.)
        extra[k].update(paired=[v.sum() for v in np.split(both,[p.split])],
                        equal=[v.sum()/100 for v in np.split(diff,[p.split])])
    if hasattr(module,'detail'):
        for k,m in module.detail(p,books,arr,cfg).items():
            extra[k].update(m)
    return extra


def decide(result,module):
    sc=result['scenarios']
    base=sc['base']
    tests=base['tests']
    raw=[]
    for k,d,_ in module.PAIRS:
        t=tests[k]
        v=base['extra'][k]
        powered=(t['powered'] and all(min(base['extra'][h]['halves'])>=20 for h in (k,d))
                 and min(v['indices'])>=20 and v['missing']<=.05*v['count'])
        if getattr(module,'MATCH',True):
            powered &= min(v['paired'])>=20
            t['checks']['relative']=min(v['equal'])>0
        if hasattr(module,'power'):
            powered &= module.power(k,base)
        t['powered']=t['checks']['coverage']=bool(powered)
        t['checks'].update(joint=sc['joint']['arms'][k]['net']>0,index=min(v['market'])>0)
        if hasattr(module,'checks'):
            t['checks'].update(module.checks(k,sc))
        raw.append(t['blocks']['21']['p'] if t['powered'] else 1.)
    for k,a in zip('ABC',holm(raw)):
        t=tests[k]
        t['adjusted']=a
        t['checks']['holm']=a<.05
        t['effect']=all(t['checks'].values())
    status='REJECT' if all(t['powered'] for t in tests.values()) else 'INSUFFICIENT'
    result['decision']='ADVANCE' if any(t['effect'] for t in tests.values()) else status


def calculate(p,module,output,n):
    rules=module.rules(p)
    pairs=module.PAIRS
    fields={}
    for k,r in rules.items():
        for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
            fields[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
    np.savez_compressed(output/'signals.npz',days=p.days.values,rf=p.rf,**fields)
    scenarios={}
    for name,cfg in SCENARIOS.items():
        b=trade(p,rules,cfg,module.GROUPS)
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


def main(action,n,name,other=None):
    assert 178<=n<=217
    if action=='publish':
        from publish_s2 import publish
        publish(name,other,sys.stdin.read(),FOLDER,178)
        return
    assert action in ('run','audit')
    module=import_module(f'series04.rules{n}')
    with attempt(other if action=='audit' else name,sources(n,module),FOLDER) as output:
        p=panel()
        index(p)
        if action=='run':
            p.rights=rights(p)
            calculate(p,module,output,n)
        else:
            from .verify import audit
            audit(p,name,n,output,FOLDER)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
