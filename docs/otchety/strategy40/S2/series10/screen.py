"""One independent T budget. No trading choice is made from the predictions."""
from collections import defaultdict
from datetime import datetime,time,timedelta
from math import fsum
import numpy as np
from k12dev import NAMES,GRID,write
from book import Scenario
from rules68 import SECTORS
from series07.at_open import mixed
from series07.orders import install,source
from .fx import features
from .fictitious import Opportunity,CLOCK,evaluate,BASE,RAW,QUAD,DELTA,QDELTA
from science.sources.conditional import _metrics
from .registry import MODELS

CODES=dict(X=BASE,R=RAW,I=DELTA,Q=QUAD,J=QDELTA)
GROUP={NAMES.index(key):[NAMES.index(w) for w in s.split() if w!=key]
       for s in SECTORS for key in s.split()}


def known_x(p,i,j,h,z,scale):
    a=h-3
    y=p.close[i,:,h-1]
    move=np.log(y/p.open[i,:,a])
    peers=np.isfinite(p.close[i,:,a:h]).all(1)&np.isfinite(move)
    peers[j]=False
    common=float(np.median(move[peers])) if peers.any() else 0.
    ids=[v for v in GROUP.get(j,[]) if peers[v]]
    similar=float(np.median(move[ids])) if ids else common
    index=np.log(p.market[i,h-1,3]/p.market[i,a,0])
    volume=np.sum(p.close[i,j,a:h]*p.volume[i,j,a:h])
    earlier=p.close[i-50:i,j,45]
    strength=(earlier[-1]-earlier.mean())/earlier.std(ddof=1)
    return (float(z),float(scale),float(h),float(index) if np.isfinite(index) else 0.,
            common,similar,float(np.log1p(volume)),float(strength),float(not np.isfinite(index)),
            float(not peers.any()),float(not ids))


def opportunity(p,r,x,z):
    d,j,h=int(r['day']),int(r['j']),int(r['buy'])
    def midnight(offset):
        return datetime.combine(p.days[d+offset].date(),time.min,tzinfo=CLOCK)
    date=midnight(0)
    opening=date+timedelta(minutes=int(GRID[h]))
    micro=timedelta(microseconds=1)
    if r['q']:
        t,k=divmod(int(r['sell']),54)
        fill=opening+2*micro
        sale=midnight(t)+timedelta(minutes=int(GRID[k]))
        gross=10000.*int(r['gross'])/int(r['debit'])
        fee=10000.*int(r['gross']-r['net'])/int(r['debit'])
    else:
        fill=sale=None
        gross=fee=0.
    settled=(sale or opening)+timedelta(minutes=10)
    return Opportunity(NAMES[j],x,z,opening,date,opening,
                       opening+micro,fill,sale,settled,gross,14.,fee)


def metrics(group):
    if not group:
        return None
    n=len(group)
    result={}
    for code,label in CODES.items():
        result[code]=dict(n=n,mse_gain=fsum(r.gross**2-(r.gross-a[label].forecast)**2
                                             for r,a in group)/n,
                          net=fsum(a[label].net for _,a in group),
                          ordered=sum(a[label].order for _,a in group),
                          filled=sum(a[label].filled for _,a in group))
    for k in MODELS[5:]:
        r=_metrics(group,CODES[k[0]],CODES[k[1]])
        r.update(mse_gain=r['base_mse']-r['new_mse'],net=r['net_delta'])
        assert abs(r['net']-r['added_net']+r['dropped_net'])<1e-6
        result[k]=r
    return result


def describe(rows,available=None):
    report=evaluate(rows,penalty=.1,quadratic=True)
    scored=report['scored']
    groups=defaultdict(list)
    for r,a in scored:
        if available is not None and (r.day,r.symbol) in available:
            groups['common_pre' if r.day.year<2019 else 'common_post'].append((r,a))
        for label in ('pre' if r.day.year<2019 else 'post',r.symbol,str(r.day.year)):
            groups[label].append((r,a))
    assert all(max(f['train_days'],default=None) is None or max(f['train_days'])<f['day']
               for f in report['folds'])
    stats={'total':metrics(scored),'pre':None,'post':None}
    stats.update({label:metrics(g) for label,g in groups.items()})
    return stats,[(r.day.isoformat(),r.symbol,*[a[model].forecast for model in CODES.values()])
                  for r,a in scored]


def prepare(p):
    src,h=source(p)
    rules=install(p,src,{'T':h})
    book=mixed(p,rules,Scenario(),[('T',)])['T']
    rows={lag:[] for lag in (0,1)}
    for r in book:
        i,j,h=p.first+int(r['day']),int(r['j']),int(r['buy'])
        x=known_x(p,i,j,h,src.shock[i,j],src.scale[i,j])
        for lag in rows:
            rows[lag].append(opportunity(p,r,x,features(p,i,j,lag)))
    return book,rows


def run(p,out):
    book,panels=prepare(p)
    np.savez_compressed(out/'opportunities.npz',T=book,
                        x=np.array([r.x for r in panels[0]]),
                        z=np.array([r.z for r in panels[0]]),late=np.array([r.z for r in panels[1]]))
    available={(a.day,a.symbol) for a,b in zip(panels[0],panels[1]) if a.z[0] and b.z[0]}
    results={}
    for lag,name in enumerate(('t','late')):
        stats,forecasts=describe(panels[lag],available)
        results[name]=stats
        write(out/(name+'.json'),forecasts)
    for group,left in results['t'].items():
        right=results['late'][group]
        if left is not None:
            assert all(left[k]==right[k] for k in ('X','Q','QX'))
    ok=all(g[part] is not None and g[part][key]['mse_gain']>0 and g[part][key]['net']>0
           for g in results.values() for part in ('pre','post') for key in ('IX','JQ'))
    report=dict(count=len(book),filled=(book['q']>0).sum(),ok=ok,comparisons=results)
    write(out/'screen.json',report)
    print(len(book),report['filled'],ok)
