"""Report the fixed predictions separately where both feeds have at least 180 rows and 80 dates."""
import json
import numpy as np
from .retry_forecast import estimate as original
from .stable import stats,c,CODES
from .screen import opportunity


def deep(fold):
    return fold['used'] and all(n>=180 and d>=80 for n,d in fold['observed'])


def estimate(panels):
    values,forecasts,folds,ok=original(panels)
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
