"""Common forecasting labels and identical eligibility at both delivery lags."""
from dataclasses import replace
from math import fsum
import numpy as np
from k12dev import write
from .screen import evaluate,CODES,metrics,prepare
from .leaders import calendar,select,panel_fields
from collections import defaultdict


def enrich(p,panel):
    peers=calendar(p)
    book,raw=panel
    for lag,rows in raw.items():
        for k,r in enumerate(book):
            i,j,h=p.first+int(r['day']),int(r['j']),int(r['buy'])
            pair=select(p,peers,i,j,h)
            fields,z=panel_fields(p,i,j,pair,lag)
            row=rows[k]
            rows[k]=replace(row,x=row.x+fields,z=z,z_at=row.x_at)
    return book,raw


def describe(rows,available):
    report=evaluate(rows,penalty=.1,quadratic=True)
    scored=report['scored']
    groups=defaultdict(list)
    for r,a in scored:
        part='pre' if r.day.year<2019 else 'post'
        for key in (part,str(r.day.year),r.symbol,'available_'+part if r.z[0] else 'missing_'+part):
            groups[key].append((r,a))
        if (r.day,r.symbol) in available:
            groups['common_'+part].append((r,a))
    stats={'total':metrics(scored),'pre':None,'post':None}
    stats.update({label:metrics(g) for label,g in groups.items()})
    for part in ('pre','post'):
        for method in ('IX','JQ'):
            value=fsum(stats[key+part][method]['net'] for key in ('available_','missing_') if key+part in stats)
            assert abs(value-stats[part][method]['net'])<1e-6
    return stats,[(r.day.isoformat(),r.symbol,*[a[model].forecast for model in CODES.values()])
                  for r,a in scored]


def run(p,out,n):
    assert n==419
    book,panels=enrich(p,prepare(p))
    np.savez_compressed(out/'opportunities.npz',T=book,
                        x=np.array([[r.x for r in rows] for rows in panels.values()]),
                        z=np.array([[r.z for r in rows] for rows in panels.values()]))
    results={}
    available={(a.day,a.symbol) for a,b in zip(panels[0],panels[1]) if a.z[0] and b.z[0]}
    for lag,name in enumerate(('t','late')):
        stats,forecasts=describe(panels[lag],available)
        results[name]=stats
        write(out/(name+'.json'),forecasts)
    ok=all(g[part] is not None and g[part][key]['mse_gain']>0 and g[part][key]['net']>0
           for g in results.values() for part in ('pre','post') for key in ('IX','JQ'))
    report=dict(count=len(book),filled=(book['q']>0).sum(),ok=ok,comparisons=results)
    write(out/'screen.json',report)
    print(len(book),report['filled'],ok)
