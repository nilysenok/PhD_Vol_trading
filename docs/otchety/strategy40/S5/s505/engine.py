"""One causal stock clock per role. Potential second rights recorded before execution."""
from collections import Counter
from dataclasses import astuple, fields
from importlib import import_module

import pandas as pd

from candidate.liquidity import rows, audit
from candidate.path import clock, evening
from candidate.projection import build
from candidate.session import binary_basis
from capital05_money import WEIGHT,NIGHT
from r05_adapter import PAPERS, TRADE, END, require
from s505 import author, peer, reserve
from s502.finance import calculate
from s505.rights import execute
from s505.schema import DAY, SLOTS, Signal, Snapshot, verify
from wave05_store import REF

COLUMNS=[f.name for f in fields(Snapshot)]
WITNESS=['w'+str(k) for k in SLOTS]+['diff_window','diff_t','diff_phase','diff_dip',
                                     'diff_depth','diff_band','diff_numeric']
LABELS='ticker date t if_x if_y diff_signal'.split()


def collect(panel, lag=2):
    scan=author.scan if panel.role=='author' else peer.scan
    units=Counter()
    context=[]
    signals={}
    records={k:[] for k in DAY}
    for d in pd.bdate_range(TRADE,END).date:
        bars=panel.rows(d)
        shadow=binary_basis(panel,d,bars,units)
        chosen=scan(bars,d,lag)
        secondary=scan(shadow,d,lag,shadow=True) if bars else chosen
        for p in PAPERS:
            item,other=chosen[p],secondary[p]
            signals[d,p]=item
            f,g=item.f,other.f
            context.append((p,d.isoformat(),*astuple(f),*item.windows,
                            item.windows!=other.windows,f.t!=g.t,f.phase!=g.phase,f.dips!=g.dips,
                            f.depth!=g.depth,f.band!=g.band,
                            any(getattr(f,k)!=getattr(g,k) for k in
                                ('u','f','pivot','q','initial','v','w','z','end','local_depth','low_v'))))
            for name in DAY:
                yes=name in item.x,name in item.y
                alt=name in other.x,name in other.y
                records[name].append((p,d.isoformat(),f.t,*yes,yes!=alt))
    frame=pd.DataFrame(context,columns=['ticker','date',*COLUMNS,*WITNESS])
    money=pd.DataFrame([(p,units[p,'bars'],units[p,'unit_ulp']) for p in PAPERS],
                       columns=['ticker','bars','unit_ulp'])
    return signals,{k:pd.DataFrame(v,columns=LABELS) for k,v in records.items()},frame,money


def recover(context,records):
    require(list(context)==['ticker','date',*COLUMNS,*WITNESS] and set(records)==set(DAY),'schema')
    keys=['ticker','date','t']
    for df in records.values():
        require(list(df)==LABELS and df[keys].equals(context[keys]) and
                df.if_x.dtype==df.if_y.dtype==bool,'decision order')
    result={}
    cols=[records[name] for name in DAY]
    for row,x,y in zip(context.itertuples(),zip(*(c.if_x for c in cols)),zip(*(c.if_y for c in cols))):
        d=pd.Timestamp(row.date).date()
        k=d,row.ticker
        snap=Snapshot(*row[3:3+len(COLUMNS)])
        require(k not in result and row.ticker in PAPERS and TRADE.date()<=d<=END.date()
                and d.weekday()<5,'decision date')
        signal=Signal(snap,tuple(row[3+len(COLUMNS):3+len(COLUMNS)+len(SLOTS)]),
                      tuple(k for k,a in zip(DAY,x) if a),tuple(k for k,b in zip(DAY,y) if b))
        verify(signal)
        result[k]=signal
    require(list(result)==[(d,p) for d in pd.bdate_range(TRADE,END).date for p in PAPERS],
            'incomplete calendar')
    return result
class Engine:
    def __init__(self,views,role):
        self.role=role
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
            self.signals,self.plans,context,units=collect(self.panel)
            require(recover(context,self.plans)==self.signals,'decision reconstruction')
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
                                 windows=list(SLOTS),due=[7,45])
