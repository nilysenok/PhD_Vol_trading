"""Lossless role-local representation of the decision prefix, including all calendar lists."""
from datetime import date
from fractions import Fraction as Q
from functools import lru_cache
import json
from operator import attrgetter
from dataclasses import fields

import numpy as np
import pandas as pd

from r05_adapter import PAPERS,TRADE,END,require
from .schema import DAY,Window,Range,Touch,Signal,Snapshot,verify

KEYS=['ticker','date']
LABELS=[*KEYS,'permission','diff_signal']
CONTEXT=[*KEYS,'facts','diff_price','diff_levels','diff_cross','diff_old','diff_ready']
get=attrgetter(*(f.name for f in fields(Snapshot)))


def scalar(v):
    if isinstance(v,Q):
        return str(v)
    if type(v) is date:
        return v.isoformat()
    raise TypeError(type(v))


def encode(s):
    return json.dumps([*get(s.f),s.flags],separators=(',',':'),allow_nan=False,default=scalar)


@lru_cache(maxsize=131072)
def number(v):
    if v is None:
        return None
    h=Q(v)
    require(str(h)==v and h>0,'noncanonical quote')
    return h


@lru_cache(maxsize=10000)
def stamp(v):
    d=date.fromisoformat(v)
    require(str(d)==v,'format')
    return d


def extent(r):
    if r is None:
        return None
    item=Range(*map(number,r[:3]),*r[3:])
    require(item.low<=item.close<=item.high and 0<=item.hi0<=item.hi1<=item.end and
            0<=item.lo0<=item.lo1<=item.end,'extent')
    return item


def decode(raw,decisions):
    fields=json.loads(raw)
    past,own,prior,counts,windows,prefix,zero,t,op,pre,closes,mask,lev,events,old,flags=fields
    spans=tuple(Window(tuple(map(stamp,d)),tuple(c),extent(r)) for d,c,r in windows)
    hits=tuple(Touch(*e[:9],tuple(e[9]),e[10]) for e in events)
    f=Snapshot(tuple(map(stamp,past)),tuple(map(stamp,own)),tuple(map(extent,prior)),
               tuple(counts),spans,prefix,zero,t,tuple(map(number,op)),tuple(map(number,pre)),
               tuple(map(number,closes)),mask,tuple(map(number,lev)),hits,
               tuple((number(x),z) for x,z in old))
    s=Signal(f,tuple(flags),decisions)
    require(encode(s)==raw,'damaged prefix')
    verify(s)
    return s


def fact(d,p,s,t):
    f,b=s.f,t.f
    return (p,d.isoformat(),encode(s),
            (f.prior,f.opening,f.closes,f.pre,f.windows)!=(b.prior,b.opening,b.closes,b.pre,b.windows),
            f.levels!=b.levels,f.touches!=b.touches,f.old!=b.old,f.missing!=b.missing)


def dense(observed):
    frames={k:[] for k in DAY}
    facts=[]
    for d,p,s,t in observed:
        facts.append(fact(d,p,s,t))
        for k in DAY:
            value=k in s.decisions
            frames[k].append((p,str(d),value,value!=(k in t.decisions)))
    return (pd.DataFrame(facts,columns=CONTEXT),
            {k:pd.DataFrame(v,columns=LABELS) for k,v in frames.items()})


def sparse(observed):
    facts=[]
    permission=np.zeros((len(DAY),len(observed)),dtype=bool)
    secondary=np.zeros_like(permission)
    pos={k:j for j,k in enumerate(DAY)}
    for i,(d,p,s,binary) in enumerate(observed):
        facts.append(fact(d,p,s,binary))
        for k in s.decisions:
            permission[pos[k],i]=True
        for k in binary.decisions:
            secondary[pos[k],i]=True
    context=pd.DataFrame(facts,columns=CONTEXT)
    plans={k:pd.DataFrame(dict(ticker=context.ticker,date=context.date,
                              permission=a,diff_signal=a^b))
           for k,a,b in zip(DAY,permission,secondary)}
    return context,plans


def restore(context,records,grid):
    require(list(context)==CONTEXT and set(records)==set(DAY) and
            len(context)==len(grid) and all(context[k].dtype==bool for k in CONTEXT[3:]),'schema')
    for df in records.values():
        require(list(df)==LABELS and df[KEYS].equals(context[KEYS]) and
                df.permission.dtype==df.diff_signal.dtype==bool,'decision order')
    result={}
    yes=zip(*(records[k].permission for k in DAY))
    for (p,ds,raw),y,key in zip(context[CONTEXT[:3]].itertuples(index=False,name=None),yes,grid):
        d=stamp(ds)
        require(key==(d,p) and key not in result,'order')
        decisions=tuple(k for k,a in zip(DAY,y) if a)
        signal=decode(raw,decisions)
        f=signal.f
        require(all(t<d for t in (*f.previous,*f.own)) and
                all(not w.dates or w.dates[-1]<d for w in f.windows),'future window')
        result[key]=signal
    require(len(result)==len(grid),'incomplete')
    return result


def recover(context,records):
    full=[(d,p) for d in pd.bdate_range(TRADE,END).date for p in PAPERS]
    return restore(context,records,full)
