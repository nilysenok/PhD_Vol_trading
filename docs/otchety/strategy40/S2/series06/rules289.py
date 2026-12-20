"""Only the earliest simultaneous set can enter a given hour."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from .rules276 import OTHERS,FILES as OLD
from .rules282 import common
from .rules272 import detail as history,checks as required,power,MATCH,VARIABLE,PAIRS,GROUPS,SLOTS
FILES=(*OLD,'rules276.py','rules282.py')


def choose(times,z,s,turn):
    hour={}
    sectors=set()
    a,b,c=set(),set(),set()
    for t in sorted(set(times.values())):
        names=sorted(j for j in times if times[j]==t)
        h=(t-10)//6
        if h not in hour:
            hour[h]=True
            a.add(min(names,key=lambda j:z[j]/s[j]))
            b.add(max(names,key=lambda j:turn[j] if np.isfinite(turn[j]) else -np.inf))
        for j in names:
            sector=min([j,*OTHERS.get(j,[])])
            if sector not in sectors:
                c.add(j)
                sectors.add(sector)
    return a,b,c


def rules(p):
    d=common(p)['D']
    filters={k:np.zeros_like(d.signal) for k in 'ABC'}
    for i in np.flatnonzero(d.signal.any(1)):
        times={j:p.entries['D'][i,j] for j in np.flatnonzero(d.signal[i])}
        v={j:cap(p,t)[i,j]/(10_000_000/17/.1) for j,t in times.items()}
        sets=choose(times,d.shock[i],d.scale[i],v)
        for k,selected in zip('ABC',sets):
            filters[k][i,list(selected)]=True
    return dict(D=d,**{k:replace(d,accept=m) for k,m in filters.items()})


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['D']
    accepted={k:x['status']!='filter' for k,x in b.items()}
    for k,x in b.items():
        seen={}
        immediate=later=0
        for r,keep in sorted(zip(x,accepted[k]),key=lambda t:(t[0]['day'],t[0]['buy'],t[0]['j'])):
            j=r['j']
            group=min([j,*OTHERS.get(j,[])]) if k=='C' else (r['buy']-cfg.delay-10)//6
            idx=r['day'],group
            first=seen.setdefault(idx,r['buy'])
            if not keep:
                immediate+=int(first==r['buy'])
                later+=int(first<r['buy'])
        removed=~accepted[k]
        extra[k].update(simultaneous=immediate,late_filter=later,
                        forgone=(ref['q'][removed]>0).sum(),other=ref['net'][removed].sum()/100,
                        disagreement=np.sum(accepted['A']!=accepted['B'])//2)
    return extra


def checks(k,s):
    t=s['base']['arms']
    def overload(key):
        return t[key]['over_buy']+t[key]['over_sell']
    return dict(**required(k,s),pressure=overload(k)<overload('D'))
