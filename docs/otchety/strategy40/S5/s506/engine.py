"""One engine per role. Validate immutable plans before using the sparse request index."""
from dataclasses import astuple, fields
from importlib import import_module
from operator import attrgetter
from time import perf_counter_ns
from types import MappingProxyType
from datetime import date

import numpy as np
import pandas as pd

from candidate.liquidity import rows, audit
from candidate.path import clock, evening
from candidate.projection import build
from capital05_money import WEIGHT,NIGHT
from r05_adapter import PAPERS, TRADE, END, require
from s505 import reserve
from s506 import author, peer
from s502.finance import calculate
from s506.rights import execute
from s506.schema import DAY, Feed, Signal, Snapshot, verify
from wave05_store import REF

COLUMNS=[f.name for f in fields(Snapshot)]
WITNESS=['diff_numeric','diff_band','diff_grid','diff_cross','diff_ready']
KEYS=['ticker','date']
LABELS=[*KEYS,'permission','diff_signal']
get=attrgetter(*COLUMNS)


def verify_bans(market,actions):
    """FULL only. Do not silently use the prior observed date for a missing last-cum."""
    days={p:set() for p in PAPERS}
    for r in actions.itertuples():
        days[r.ticker].add(r.last_cum)
    for p in PAPERS:
        b=market['bary'][p]
        require(days[p]<=set(pd.DatetimeIndex(b.den.unique())),
                'last_cum date missing')
        require(np.array_equal(b.den.isin(days[p]),b.zapret_div),'shifted FULL ban')


def witness(x,y):
    return (any(getattr(x,k)!=getattr(y,k) for k in ('prev_close','l','u','o','open1','p',
              'h','w','v','local_low','z','low10','high10','low_z','high_z','c1','c6','c10','c11','c12')),
            x.g!=y.g or x.d!=y.d,
            any(getattr(x,k)!=getattr(y,k) for k in
                ('can_a','can_h','can_l','can_j','local_free','local_fixed','forced')),
            x.crossings!=y.crossings or x.prior_u!=y.prior_u,x.missing!=y.missing)


def dense(observed):
    frames={k:[] for k in DAY}
    facts=[]
    for d,p,s,binary in observed:
        facts.append((p,str(d),*astuple(s.f),*witness(s.f,binary.f)))
        for k in DAY:
            value=k in s.decisions
            frames[k].append((p,str(d),value,value!=(k in binary.decisions)))
    return (pd.DataFrame(facts,columns=KEYS+COLUMNS+WITNESS),
            {k:pd.DataFrame(v,columns=LABELS) for k,v in frames.items()})


def sparse(observed):
    facts=[]
    permission=np.zeros((len(DAY),len(observed)),dtype=bool)
    secondary=np.zeros_like(permission)
    pos={k:j for j,k in enumerate(DAY)}
    for i,(d,p,s,binary) in enumerate(observed):
        facts.append((p,d.isoformat(),*get(s.f),*witness(s.f,binary.f)))
        for k in s.decisions:
            permission[pos[k],i]=True
        for k in binary.decisions:
            secondary[pos[k],i]=True
    context=pd.DataFrame(facts,columns=KEYS+COLUMNS+WITNESS)
    plans={k:pd.DataFrame(dict(ticker=context.ticker,date=context.date,
                              permission=a,diff_signal=a^b))
           for k,a,b in zip(DAY,permission,secondary)}
    return context,plans


def recover(context,records):
    require(list(context)==KEYS+COLUMNS+WITNESS and set(records)==set(DAY),'schema')
    for df in records.values():
        require(list(df)==LABELS and df[KEYS].equals(context[KEYS]) and
                df.permission.dtype==df.diff_signal.dtype==bool,'decision order')
    result={}
    yes=zip(*(records[k].permission for k in DAY))
    for row,y in zip(context.itertuples(index=False,name=None),yes):
        p,ds=row[:2]
        d=date.fromisoformat(ds)
        require((d,p) not in result and str(d)==ds,'decision date')
        signal=Signal(Snapshot(*row[2:2+len(COLUMNS)]),tuple(k for k,a in zip(DAY,y) if a))
        verify(signal)
        result[d,p]=signal
    require(list(result)==[(d,p) for d in pd.bdate_range(TRADE,END).date for p in PAPERS],
            'incomplete calendar')
    return result


def group(plans):
    items={(k,p):[] for k in DAY for p in PAPERS}
    for (d,p),s in plans.items():
        for k in s.decisions:
            items[k,p].append(d)
    return MappingProxyType({k:tuple(v) for k,v in items.items()})


def collect(panel,timers):
    scan=author.scan if panel.role=='author' else peer.scan
    feed=Feed(panel)
    observed=list(scan(feed))
    if timers is not None:
        start=perf_counter_ns()
        old,full=dense(observed)
        timers['dense_ns']=perf_counter_ns()-start
    start=perf_counter_ns()
    context,plans=sparse(observed)
    took=perf_counter_ns()-start
    expected={(d,p):s for d,p,s,_ in observed}
    approved=recover(context,plans)
    require(expected==approved,'reconstruction')
    if timers is not None:
        timers['sparse_ns']=took
        pd.testing.assert_frame_equal(context,old,check_exact=True)
        for k in DAY:
            pd.testing.assert_frame_equal(plans[k],full[k],check_exact=True)
        require(recover(old,full)==approved,'baseline reconstruction')
        start=perf_counter_ns()
        reference={(k,p):tuple(d for (d,symbol),s in expected.items() if symbol==p and k in s.decisions)
                   for k in DAY for p in PAPERS}
        timers['direct_ns']=perf_counter_ns()-start
    start=perf_counter_ns()
    indexed=group(approved)
    if timers is not None:
        timers['indexed_ns']=perf_counter_ns()-start
        require(reference==indexed,'date order')
        timers.update(dates=len(approved),empty=sum(not s.decisions for s in approved.values()),
                      tables=len(DAY),requests=sum(map(len,indexed.values())))
    units=pd.DataFrame([(p,feed.bars[p],feed.unit[p]) for p in PAPERS],
                       columns=['ticker','bars','unit_ulp'])
    return indexed,plans,context,units

class Engine:
    def __init__(self,views,role,timers=None):
        self.timers=timers
        self.role=role
        verify_bans(views[0],views[3]['original_dividends'])
        self.market=views[0]
        self.panel=build(views,role)
        self.openings=clock(self.market)
        self.ref=self.signals=None

    def compute(self,name):
        if name=='REF118':
            require(self.ref is None,'reference already built')
            mod=import_module('c118_'+('independent_' if self.role=='independent' else '')+'pipeline')
            full=mod.central_result(self.market,REF,years=range(2015,2022),offset=0)
            view=full['views']['primary']
            self.ref=view['tables']
            self.nights=evening(self.ref['events'])
            return self.ref,mod.score_result(full,'S5')['primary'],view['metadata']
        require(self.ref is not None,'missing REF')
        if name=='E_REF':
            require(self.signals is None,'duplicate plans')
            self.signals,self.plans,context,units=collect(self.panel,self.timers)
        require(self.signals is not None,'missing plans')
        binary,orders=execute(self.market,self.role,name,self.signals,self.nights,self.openings)
        tables,score=calculate(self.market,self.role,binary,orders)
        tables['cash']=rows(tables['trades'])
        balance=audit(tables['trades'],tables['cash'])
        tables["requests"]=reserve.attach(orders,tables["trades"])
        balance["full_short"]=reserve.check(tables["requests"],tables["trades"])
        if name in self.plans:
            tables['opportunity']=self.plans[name]
        if name=='E_REF':
            tables.update(context=context,units=units)
            for k in NIGHT:
                tables[k]=self.ref[k].copy()
            tables['ledger'][['old_x','x','delta_x','fee']]*=WEIGHT
        return tables,score,dict(book=name,lag=2,weight='2000/2001',cash=balance,
                                 windows=[12],due=[45])
