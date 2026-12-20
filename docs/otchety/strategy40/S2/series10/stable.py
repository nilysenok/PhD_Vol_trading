"""One unchanged opportunity calendar. Restrict additional information to observed rows."""
from datetime import datetime,time
from collections import defaultdict
from math import fsum
import numpy as np
from .screen import CODES,metrics
from science.sources import conditional as c
from science.sources.stable_observed import predict


def stats(scored,available):
    groups=defaultdict(list)
    for r,a in scored:
        part='pre' if r.day.year<2019 else 'post'
        for key in (part,str(r.day.year),r.symbol,'available_'+part if r.x[-1] else 'missing_'+part):
            groups[key].append((r,a))
        if (r.day,r.symbol) in available:
            groups['common_'+part].append((r,a))
    result={'total':metrics(scored),'pre':None,'post':None}
    result.update({k:metrics(rows) for k,rows in groups.items()})
    for part in ('pre','post'):
        if not result[part]:
            continue
        if 'missing_'+part in result:
            for pair in ('IX','RX','IR','JQ'):
                test=result['missing_'+part][pair]
                assert test['mse_gain']==test['net']==test['orders_changed']==0
        for pair in ('IX','JQ'):
            value=fsum(result[k+part][pair]['net'] for k in ('available_','missing_') if k+part in result)
            assert abs(result[part][pair]['net']-value)<1.e-6
    return result


def estimate(panels):
    assert set(panels)=={0,1}
    def shared(r):
        return r.symbol,r.x_at,r.order,r.fill,r.exit,r.known,r.gross,r.quote,r.fee
    paired={}
    for lag in (0,1):
        paired[lag]=sorted(panels[lag],key=lambda r:(r.order,r.symbol))
    assert [shared(r) for r in paired[0]]==[shared(r) for r in paired[1]]
    periods=defaultdict(list)
    for idx,row in enumerate(paired[0]):
        periods[row.day].append(idx)
    observed={z:np.array([bool(r.x[-1]) for r in rows]) for z,rows in paired.items()}
    for rows in paired.values():
        assert all(r.x[-1] in (0,1) and (r.x[-1] or not any(r.z)) for r in rows)
    available={(r.day,r.symbol) for r,t in zip(paired[0],paired[1]) if r.x[-1] and t.x[-1]}
    stop={day:max(paired[0][i].known for i in idx) for day,idx in periods.items()}
    history={z:[] for z in paired}
    folds=[]
    for d,query in periods.items():
        limit=datetime.combine(d,time.min,tzinfo=c.CLOCK)
        days=[a for a in periods if a<d and stop[a]<limit]
        train=[i for a in days for i in periods[a]]
        columns={}
        ready=[(int(m[train].sum()),sum(bool(m[periods[a]].any()) for a in days))
               for m in observed.values()]
        keep=len(train)>=60 and len(days)>=40 and all(v>=30 and t>=20 for v,t in ready)
        item=dict(day=d.isoformat(),samples=len(query),dates=len(days),rows=len(train),
                  observed=ready,columns=columns,used=keep)
        folds.append(item)
        if not keep:
            continue
        for lag,rows in paired.items():
            current=[rows[i] for i in query]
            masks=observed[lag]
            result,count=predict([rows[i] for i in train],current,masks[train],masks[query],penalty=.1)
            columns[str(lag)]=count
            for i,r in enumerate(current):
                a={label:c._score(r,float(result[label][i])) for label in CODES.values()}
                if not r.x[-1]:
                    assert a[c.RAW]==a[c.BASE]==a[c.DELTA] and a[c.QDELTA]==a[c.QUAD]
                history[lag].append((r,a))
    values={}
    forecasts={}
    for lag,key in enumerate(('t','late')):
        group=history[lag]
        values[key]=stats(group,available)
        forecasts[key]=[(r.day.isoformat(),r.symbol,*[a[model].forecast for model in CODES.values()])
                        for r,a in group]
    ok=all(g[t] and g[t][k]['mse_gain']>0 and g[t][k]['net']>0 for g in values.values()
           for t in ('pre','post') for k in ('IX','JQ'))
    return values,forecasts,folds,ok


def run(p,out,n):
    from .study import module
    from k12dev import write
    book,panels=module(n).prepare(p)
    np.savez_compressed(out/'opportunities.npz',X=book,
                        x=np.array([[r.x for r in rows] for rows in panels.values()]),
                        z=np.array([[r.z for r in rows] for rows in panels.values()]))
    report,forecasts,folds,ok=estimate(panels)
    for key,data in forecasts.items():
        write(out/(key+'.json'),data)
    write(out/'folds.json',folds)
    write(out/'screen.json',dict(count=len(book),filled=(book['q']>0).sum(),ok=ok,comparisons=report))
    print(len(book),(book['q']>0).sum(),len(forecasts['t']),ok)
