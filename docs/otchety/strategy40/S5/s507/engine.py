"""S5-07. Independent role creation, immutable plan recovery, one call per book."""
from importlib import import_module
from time import perf_counter_ns
from types import MappingProxyType

import numpy as np
import pandas as pd

from candidate.liquidity import rows, audit
from candidate.path import clock, evening
from candidate.projection import build
from capital05_money import WEIGHT,NIGHT
from r05_adapter import PAPERS, TRADE, END, require
from s505 import reserve
from s507 import author, peer
from s502.finance import calculate
from s507.rights import execute
from s506.schema import Feed
from s506.engine import verify_bans
from s507.codec import dense,sparse,recover
from s507.schema import DAY,NAMES
from wave05_store import REF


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
    require(len(observed)==len(expected) and expected==approved,'reconstruction')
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
        require(role in ('author','independent'),'role')
        self.called=[]
        self.timers=timers
        self.role=role
        verify_bans(views[0],views[3]['original_dividends'])
        self.market=views[0]
        self.panel=build(views,role)
        self.openings=clock(self.market)
        self.ref=self.signals=None

    def compute(self,name):
        require(len(self.called)<len(NAMES) and name==NAMES[len(self.called)],'call sequence')
        self.called.append(name)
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
                                 windows=[6],due=[45])
