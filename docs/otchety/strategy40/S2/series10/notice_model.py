"""Only past predictors enter weights. The response is used subsequently for verification."""
from datetime import datetime,time
import json
from collections import defaultdict
import numpy as np
from k12dev import write
from .screen import opportunity,CODES
from .stable import c
from .retry_forecast import predict
from .support import estimate,deep
from science.sources.influence import weights


def diagnostics(old,new,published):
    def arrays(rows):
        return [np.asarray([getattr(r,k) for r in rows],float) for k in ('x','z')]+[
            np.array([bool(r.x[-1]) for r in rows])]
    w=weights(*arrays(old),*arrays(new),penalty=.1)
    group=np.unique([r.day.toordinal() for r in old],return_inverse=True)[1]
    codes=np.unique([published.get(r.day,0) for r in old],return_inverse=True)[1]
    mask=np.array([bool(published.get(r.day,0)) for r in old])
    def info(row):
        days=np.bincount(group,weights=row)
        by_notice=np.bincount(codes[mask],weights=row[mask]) if mask.any() else [0.]
        return [float(max(abs(days))),float(max(np.bincount(group,weights=abs(row)))),
                float(np.linalg.norm(days)),float(max(map(abs,by_notice)))]
    rows=[]
    for j,item in enumerate(new):
        x,q=w[c.BASE][j],w[c.QUAD][j]
        i=w[c.DELTA][j]-x
        h=w[c.QDELTA][j]-q
        if not item.x[-1]:
            assert not np.any(i) and not np.any(h)
        rows.append(dict(day=item.day.isoformat(),name=item.symbol,known=int(item.x[-1]),
             event=int(item.z[0]),source=published.get(item.day,0),
             X=info(x),Q=info(q),IX=info(i),JQ=info(h)))
    return rows,w


def survey(panels,calendar):
    result={}
    dates=defaultdict(list)
    first,second=[sorted(panels[j],key=lambda r:(r.order,r.symbol)) for j in (0,1)]
    assert [(r.day,r.symbol,r.known) for r in first]==[(r.day,r.symbol,r.known) for r in second]
    for i,r in enumerate(first):
        dates[r.day].append(i)
    finished={t:max(first[i].known for i in g) for t,g in dates.items()}
    for lag,x in enumerate((first,second)):
        notes=calendar[lag]
        facts={d:set(x[k].z[0] for k in ids) for d,ids in dates.items()}
        assert all(len(t)==1 for t in facts.values())
        assert all(bool(r.x[-1])==bool(notes.get(r.day,0)) for r in x)
        result[lag]=out=[]
        for d,query in dates.items():
            cut=datetime.combine(d,time.min,tzinfo=c.CLOCK)
            days=[t for t in dates if t<d and finished[t]<cut]
            rows=[i for t in days for i in dates[t]]
            if len(days)<40 or len(rows)<60:
                continue
            nday=[sum(bool(cal.get(t)) for t in days) for cal in calendar.values()]
            nrow=[sum(bool(cal.get(first[k].day)) for k in rows) for cal in calendar.values()]
            if min(nday)<20 or min(nrow)<30:
                continue
            old,now=[x[i] for i in rows],[x[i] for i in query]
            summary,coeff=diagnostics(old,now,notes)
            y=np.array([r.gross for r in old])
            check={model:v@y for model,v in coeff.items()}
            for pos,stat in enumerate(summary):
                stat.update(train=len(rows),dates=len(days),events=sum(1 in facts[t] for t in days),
                            observed=[nrow[lag],nday[lag]],prediction=[float(check[k][pos]) for k in CODES.values()])
                out.append(stat)
    return result


def estimate_all(p,panels):
    measured=survey(panels,p.notice)
    result,forecasts,folds,ok=estimate(panels)
    dates={r['day']:r for r in folds}
    for lag,timing in enumerate(('t','late')):
        assert len(measured[lag])==len(forecasts[timing])
        for item,record in zip(measured[lag],forecasts[timing]):
            d,name,*observed=record
            assert (item['day'],item['name'])==(d,name)
            f=dates[d]
            assert item['train']==f['rows'] and item['dates']==f['dates']
            assert item['observed']==list(f['observed'][lag])
            v=item.pop('prediction')
            assert np.allclose(v,observed,rtol=1.e-9,atol=1.e-6)
            item['error']=max(abs(a-b) for a,b in zip(v,observed))
            item['deep']=deep(f)
    return result,forecasts,folds,ok,measured


def run(p,out,n):
    from .study import module
    from k12dev import write
    book,panels=module(n).prepare(p)
    np.savez_compressed(out/'opportunities.npz',T=book,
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
        book,x,z=data['T'],data['x'],data['z']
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
    output,forecasts,folds,ok,checks=estimate_all(p,rows)
    assert json.loads((folder/'weights.json').read_text())==json.loads(json.dumps(checks))
    assert report['comparisons']==output and report['ok']==ok
    assert (report['count'],report['filled'])==(len(book),(book['q']>0).sum())
    assert json.loads((folder/'folds.json').read_text())==json.loads(json.dumps(folds))
    for k,data in forecasts.items():
        assert [list(r) for r in data]==json.loads((folder/(k+'.json')).read_text())
    p.screen_book=book
    p.screen_ok=ok
