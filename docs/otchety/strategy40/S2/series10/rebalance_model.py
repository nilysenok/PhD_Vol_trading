"""One period per announced issue. Purge both feeds before all fits and weight calculations."""
from datetime import datetime,time
from collections import defaultdict
from .stable import c,stats,CODES
from .support import deep
from .notice_model import diagnostics
from .retry_forecast import predict
import json
import numpy as np
from k12dev import write
from .screen import opportunity


def estimate_primary(panels,calendar):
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
    measured={z:[] for z in paired}
    folds=[]
    for d,query in periods.items():
        limit=datetime.combine(d,time.min,tzinfo=c.CLOCK)
        earlier=[a for a in periods if a<d and stop[a]<limit]
        blocked={v[d] for v in calendar.values() if d in v}
        days=[a for a in earlier if not any(v.get(a) in blocked for v in calendar.values())]
        train_sources=[sorted({v[a] for a in days if a in v}) for v in calendar.values()]
        assert not blocked.intersection(*train_sources) and not any(blocked.intersection(a) for a in train_sources)
        train=[i for a in days for i in periods[a]]
        columns={}
        ready=[(int(m[train].sum()),sum(bool(m[periods[a]].any()) for a in days))
               for m in observed.values()]
        keep=len(train)>=60 and len(days)>=40 and all(v>=30 and t>=20 for v,t in ready)
        item=dict(day=d.isoformat(),samples=len(query),dates=len(days),rows=len(train),
                  observed=ready,columns=columns,used=keep,
                  blocked=sorted(blocked),purged=len(earlier)-len(days),train_sources=train_sources)
        folds.append(item)
        if not keep:
            continue
        for lag,rows in paired.items():
            current=[rows[i] for i in query]
            masks=observed[lag]
            result,count=predict([rows[i] for i in train],current,masks[train],masks[query],penalty=.1)
            training=[rows[i] for i in train]
            notes=calendar[lag]
            assert all(bool(r.x[-1])==(r.day in notes) for r in training+current)
            summary,coeff=diagnostics(training,current,notes)
            y=np.array([r.gross for r in training])
            test={model:c._product(v,y) for model,v in coeff.items()}
            assert all(np.isfinite(u).all() for u in test.values())
            assert all(np.isfinite(u).all() for u in result.values())
            events=len({r.day for r in training if r.z[0]})
            for pos,stat in enumerate(summary):
                a=[test[k][pos] for k in CODES.values()]
                b=[result[k][pos] for k in CODES.values()]
                assert np.allclose(a,b,rtol=1.e-9,atol=1.e-6)
                stat.update(train=len(training),dates=len(days),events=events,observed=ready[lag],
                            deep=deep(item),error=float(max(abs(u-v) for u,v in zip(a,b))))
                measured[lag].append(stat)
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
    return values,forecasts,folds,ok,measured


def estimate_all(p,panels):
    values,forecasts,folds,ok,measured=estimate_primary(panels,p.notice)
    dates={f['day'] for f in folds if deep(f)}
    available=set.intersection(*({(r.day,r.symbol) for r in group if r.x[-1]} for group in panels.values()))
    for i,lag in enumerate(('t','late')):
        rows={(r.day.isoformat(),r.symbol):r for r in panels[i]}
        assert len(rows)==len(panels[i])
        group=[]
        for d,name,*pred in forecasts[lag]:
            if d in dates:
                r=rows[d,name]
                group.append((r,{k:c._score(r,v) for k,v in zip(CODES.values(),pred)}))
        extra=stats(group,available)
        for part in ('pre','post','common_pre','common_post'):
            values[lag]['deep_'+part]=extra.get(part)
    return values,forecasts,folds,ok,measured


def run(p,out,n):
    from .study import module
    from k12dev import write
    book,panels=module(n).prepare(p)
    np.savez_compressed(out/'opportunities.npz',F=book,
                        x=np.array([[r.x for r in rows] for rows in panels.values()]),
                        z=np.array([[r.z for r in rows] for rows in panels.values()]))
    report,forecasts,folds,ok,checks=estimate_all(p,panels)
    write(out/'weights.json',checks)
    for key,data in forecasts.items():
        write(out/(key+'.json'),data)
    write(out/'folds.json',folds)
    write(out/'screen.json',dict(count=len(book),filled=(book['q']>0).sum(),ok=ok,comparisons=report))
    print(len(book),(book['q']>0).sum(),len(forecasts['t']),ok)


def verify_screen(p,folder,features):
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['F'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    assert x.shape[:2]==z.shape[:2]==(2,len(book))
    rows={0:[],1:[]}
    for lag in rows:
        for r,v,u in zip(book,x[lag],z[lag]):
            i,j=p.first+int(r['day']),int(r['j'])
            hour=45
            assert hour==r['buy']
            old,new=features(p,i,j,hour,lag)
            assert np.allclose(old,v,rtol=1.e-9,atol=1.e-10)
            assert np.allclose(new,u,rtol=1.e-9,atol=1.e-10)
            rows[lag].append(opportunity(p,r,tuple(v),tuple(u)))
    report=json.loads((folder/'screen.json').read_text())
    output,forecasts,folds,ok,checks=estimate_all(p,rows)
    assert json.loads((folder/'weights.json').read_text())==json.loads(json.dumps(checks))
    assert report['comparisons']==output and report['ok']==ok
    assert (report['count'],report['filled'])==(len(book),(book['q']>0).sum())
    assert json.loads((folder/'folds.json').read_text())==json.loads(json.dumps(folds))
    for k,data in forecasts.items():
        assert [list(r) for r in data]==json.loads((folder/(k+'.json')).read_text())
    p.screen_book=book
    p.screen_ok=ok
