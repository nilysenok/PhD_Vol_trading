"""Same one-day folds as stable, fixed GELSS projection and prefix check."""
import json
from datetime import datetime,time
from collections import defaultdict
import numpy as np
from k12dev import NAMES,sha
from .stable import stats,c,CODES
from .screen import opportunity
from science.sources.reliable_observed import predict

PREFIX='c1d45e4a3cd7de518418bcbcbe5242f0fcfb609f9c2e7c0255bf8e87606b85c3'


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
    if n==423:
        assert sha(out/'opportunities.npz')==PREFIX
    report,forecasts,folds,ok=estimate(panels)
    for key,data in forecasts.items():
        write(out/(key+'.json'),data)
    write(out/'folds.json',folds)
    write(out/'screen.json',dict(count=len(book),filled=(book['q']>0).sum(),ok=ok,comparisons=report))
    print(len(book),(book['q']>0).sum(),len(forecasts['t']),ok)


def verify_screen(p,folder,features):
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['X'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    assert x.shape[:2]==z.shape[:2]==(2,len(book))
    rows={0:[],1:[]}
    for lag in rows:
        for r,v,u in zip(book,x[lag],z[lag]):
            i,j=p.first+int(r['day']),int(r['j'])
            hour=int(p.raw[1][i,j])
            assert hour==r['buy']
            old,new=features(p,i,j,hour,lag)
            assert np.allclose(old,v,rtol=1.e-9,atol=1.e-10)
            assert np.allclose(new,u,rtol=1.e-9,atol=1.e-10)
            rows[lag].append(opportunity(p,r,tuple(v),tuple(u)))
    report=json.loads((folder/'screen.json').read_text())
    output,forecasts,folds,ok=estimate(rows)
    assert report['comparisons']==output and report['ok']==ok
    assert (report['count'],report['filled'])==(len(book),(book['q']>0).sum())
    assert json.loads((folder/'folds.json').read_text())==json.loads(json.dumps(folds))
    for k,data in forecasts.items():
        assert [list(r) for r in data]==json.loads((folder/(k+'.json')).read_text())
    p.screen_book=book
    p.screen_ok=ok



from statistics import mean,stdev
from math import isfinite
from .verify423 import origin,features
from .verify_metal import observation


def analyze(p,folder):
    p.raw=origin(p)
    p.answers={}
    p.prior={}
    for i,j in zip(*np.where(p.raw[0])):
        old=p.close[i-50:i,j,45]
        v='absent'
        if len(old)==50 and all(map(isfinite,old)) and max(old)>min(old):
            v='strong' if old[-1]>mean(old)+stdev(old) else 'weak'
        p.prior[i,j]=v
        for lag in (0,1):
            p.answers[i,j,lag]=observation(p,i,j,lag)
    verify_screen(p,folder,features)


