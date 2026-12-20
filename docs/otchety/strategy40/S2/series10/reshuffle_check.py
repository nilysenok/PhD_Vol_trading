"""Reconstruct calendar windows and the price states without consulting any execution."""
from collections import defaultdict
import json
from statistics import median
from math import log,isfinite
import re
import numpy as np
from .verify431 import rank,strike
from .rebalance_model import verify_screen


def outside(line):
    name=re.sub(r'[^A-ZА-ЯЁ]','',line.upper())
    return not re.search('МЕЧЕЛ|ЛСР|MECHEL|LSR',name)


def reconstruct(p,view):
    p.notice={}
    p.labels={}
    p.sched={}
    for lag in (0,1):
        p.notice[lag]=message={}
        for i,d in enumerate(p.calendar.date):
            label='unknown'
            values=(0,0,0,0,0)
            if i>=lag and p.calendar[i-lag].year>=2015:
                at=p.calendar[i-lag].date()
                current=[r for r in view(at) if r[1]>=d]
                if current:
                    (pub,e,up,down),=current
                    assert pub<at and at<=d<=e
                    if d==e:
                        label='effective'
                    else:
                        a,r=map(lambda z:len(list(filter(outside,z))),(up,down))
                        if a==r==0:
                            label='cleaned' if up or down else 'empty'
                        elif a*r==0:
                            label='remove' if r else 'add'
                        else:
                            label='both' if a==r else ('less' if r>a else 'more')
                        issue=message[d]=pub.toordinal()
                        values=(issue,a,r,(e-d).days,(e.year-2015)*4+(e.month+2)//3)
            p.labels[i,lag]=label
            p.sched[i,lag]=values


def fields(p,i,j):
    from k12dev import NAMES
    names=next(([v for v in group.split() if v!=NAMES[j]]
                for group in ('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM')
                if NAMES[j] in group.split()),[])
    rates=[strike(p,i,k,42) for k in range(17)]
    peers=[rates[NAMES.index(k)] for k in names]
    other=median(peers) if peers and all(map(isfinite,peers)) else None
    data=[v for v in rates if isfinite(v)]
    breadth=sum(round(v,10)<0 for v in data)
    wide=len(data)>=12 and breadth>=9
    pressure=wide and round(median(data),10)<=-.0014
    local=(len(data)>=12 and other is not None and round(other,10)<0 and
           round(rates[j]-other,10)<=-.0014)
    m=log(p.market[i,44,3]/p.market[i,42,0])
    return (rates[j],len(data),breadth,median(data),other or 0.,other is None,
            m if isfinite(m) else 0.,not isfinite(m),wide,pressure,local)


def season(d):
    return d.month in (3,6,9,12) and d.day<22


def features(p,i,j,h,lag):
    assert h==45
    d=p.calendar[i].date()
    stamp,a,r,days,q=p.sched[i,lag]
    old=(*p.facts[i,j],*(d.isoweekday()==k for k in range(1,6)),d.day,d.month,season(d),days,stamp!=0)
    return old,(a!=0 or r!=0,a,r)


def analyze(p,folder):
    active,values,_=rank(p)
    p.raw=active,np.full(active.shape,45),values
    p.facts={(i,j):fields(p,i,j) for i,j in zip(*np.where(active))}
    verify_screen(p,folder,features)
    folds=json.loads((folder/'folds.json').read_text())
    seen=defaultdict(set)
    done={}
    days=p.days.date
    for fold,r in zip(folds,p.screen_book):
        d=days[r['day']]
        current={source[d] for source in p.notice.values() if d in source}
        assert fold['day']==d.isoformat() and sorted(current)==fold['blocked']
        earlier={a for a in done if done[a]<d}
        exclude=set()
        for code in current:
            exclude.update(seen[code])
        assert len(earlier&exclude)==fold['purged']
        training=earlier-exclude
        assert len(training)==fold['dates']==fold['rows']
        for lag in (0,1):
            saved=set(fold['train_sources'][lag])
            counts=[p.notice[lag][a] for a in training if a in p.notice[lag]]
            assert saved==set(counts) and not saved&current
            assert fold['observed'][lag]==[len(counts),len(counts)]
        done[d]=days[int(r['day'])+max(0,int(r['sell'])//54)]
        for code in current:
            seen[code].add(d)
    assert len(folds)==len(done)


def applies(p,k,i):
    if k in 'TF':
        return False
    if k in 'UVW':
        return True
    if k in 'PQR':
        return season(p.calendar[i])
    issue,a,r,_,_=p.sched[i,int(k in 'LMN')]
    if not issue:
        return False
    if k in 'HJK':
        return a==r==0
    if k in 'XYZ':
        return True
    return (a>r if k in ('A','L') else a<r if k in ('B','M') else min(a,r)>0)
