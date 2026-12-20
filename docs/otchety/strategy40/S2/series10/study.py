"""One opportunity set per card. All other decisions are explicitly separated."""
import csv
import io
import sys
import json
from importlib import import_module
import numpy as np
from k12dev import write
from .registry import MAIN,MODELS,SCENARIOS
from .models import describe


def module(n):
    assert 420<=n<=457
    return import_module('series10.rules'+str(n))


def requests(n):
    rule=module(n)
    for lag in ('t','late'):
        for sample in ('','_common'):
            for key in MODELS:
                if lag=='late' and key in ('X','Q','QX') and not rule.SHIFT_X:
                    continue
                for m in ('net','mse_gain'):
                    yield 'screen',lag+sample,key,m
    for env in SCENARIOS:
        for key in rule.BOOKS:
            yield 'run',env,key,'net'
            yield 'run',env,key,'index'
        for pair in rule.CONTRASTS:
            yield 'run',env,pair,'difference'
        for key,m in rule.MORE:
            yield 'run',env,key,m
        for k,r,_ in rule.PAIRS:
            for m in ('debit','exposure','own_available'):
                yield 'run',env,k+r,m
            if env=='base':
                for block in (10,42):
                    yield 'run',env,k+r,'block'+str(block)
            if env in MAIN:
                for target in (k,k+r):
                    for mode in ('minus3','minus3stock'):
                        yield 'run',env,target,mode
        for timing in ('t','late'):
            for band in rule.BANDS:
                yield 'run',env,'T_'+timing,band


def rows(n):
    result={}
    pairs=[k+r for k,r,_ in module(n).PAIRS]
    for role,condition,key,measure in requests(n):
        uid='.'.join(('S2','10',str(n),'v1',role,condition,key,measure))
        assert uid not in result
        primary=(role=='run' and condition=='base' and key in pairs and measure=='difference')
        result[uid]=(role,condition,key,measure,'primary' if primary else 'additional')
    assert sum(v[-1]=='primary' for v in result.values())==3
    return result


def sheet(n):
    s=io.StringIO()
    w=csv.writer(s,lineterminator='\n')
    w.writerow(['id','role','environment','target','metric','family'])
    for k,r in rows(n).items():
        w.writerow([k,*r])
    return s.getvalue()


def run(p,out,n):
    rule=module(n)
    book,panels=rule.prepare(p)
    np.savez_compressed(out/'opportunities.npz',T=book,
                        x=np.array([[r.x for r in rows] for rows in panels.values()]),
                        z=np.array([[r.z for r in rows] for rows in panels.values()]))
    results={}
    available={(a.day,a.symbol) for a,b in zip(panels[0],panels[1]) if a.z[0] and b.z[0]}
    for lag,name in enumerate(('t','late')):
        stats,forecasts=describe(panels[lag],available)
        results[name]=stats
        write(out/(name+'.json'),forecasts)
    if not rule.SHIFT_X:
        for part in ('total','pre','post','common_pre','common_post'):
            a,b=(r.get(part) for r in results.values())
            assert (not a and not b) or all(a[k]==b[k] for k in ('X','Q','QX'))
    ok=all(g[part] is not None and g[part][key]['mse_gain']>0 and g[part][key]['net']>0
           for g in results.values() for part in ('pre','post') for key in ('IX','JQ'))
    report=dict(count=len(book),filled=(book['q']>0).sum(),ok=ok,comparisons=results)
    write(out/'screen.json',report)
    print(len(book),report['filled'],ok)


def verify_panel(p,folder,features):
    from k12dev import NAMES
    from .screen import opportunity
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['T'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    assert x.shape[:2]==z.shape[:2]==(2,len(book))
    report=json.loads((folder/'screen.json').read_text())
    available={(p.days[int(r['day'])].date(),NAMES[int(r['j'])]) for r,a,b in zip(book,*z)
               if a[0]==1 and b[0]==1}
    for lag,timing in enumerate(('t','late')):
        panel=[]
        for r,v,u in zip(book,x[lag],z[lag]):
            i,j=p.first+int(r['day']),int(r['j'])
            hour=int(p.raw[1][i,j])
            assert hour==r['buy']
            old,new=features(p,i,j,hour,lag)
            assert np.allclose(old,v,rtol=1e-10,atol=1e-11)
            assert np.allclose(new,u,rtol=1e-10,atol=1e-11)
            panel.append(opportunity(p,r,tuple(v),tuple(u)))
        summary,predictions=describe(panel,available)
        forecasts=json.loads((folder/(timing+'.json')).read_text())
        assert [list(row) for row in predictions]==forecasts
        assert report['comparisons'][timing]==summary
    expected_ok=all(t[part] is not None and
        all(t[part][k]['net']>0 and t[part][k]['new_mse']<t[part][k]['base_mse'] for k in ('IX','JQ'))
        for t in report['comparisons'].values() for part in ('pre','post'))
    assert report['ok']==expected_ok
    p.screen_book=book
    p.screen_ok=expected_ok


if __name__=='__main__':
    print(sheet(int(sys.argv[1])),end='')
