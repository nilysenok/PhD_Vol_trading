"""One causal clock per role. No prior trading output is used as a signal."""
from collections import Counter
from dataclasses import astuple, fields
from importlib import import_module

import pandas as pd

from candidate.liquidity import rows, audit
from candidate.path import clock, evening
from candidate.projection import build
from candidate.session import binary_basis
from capital05_money import WEIGHT,NIGHT
from conditional.schedule05 import Decision, address
from r05_adapter import PAPERS, TRADE, END, require
from s504 import author, peer
from s502.finance import calculate
from s504.rights import execute
from s504.schema import DAY, Result, Snapshot, verify
from wave05_store import REF

COLUMNS=[f.name for f in fields(Snapshot)]
WITNESS=['w16','w32','diff_window','diff_depth','diff_band','diff_er','diff_spread',
         'diff_g','diff_steps','diff_range','diff_numeric']
LABELS='ticker date t k structural rule target known diff_signal diff_target'.split()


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
            item=chosen[p]
            signals[d,p]=item
            f,g=item.facts,secondary[p].facts
            context.append((p,d.isoformat(),*astuple(f),*item.windows,
                            item.windows!=secondary[p].windows,f.depth!=g.depth,f.band!=g.band,
                            f.efficiency!=g.efficiency,f.spread!=g.spread,f.shrink!=g.shrink,
                            (f.impulse,f.easing,f.acceleration)!=(g.impulse,g.easing,g.acceleration),
                            (f.lift,f.wider,f.higher)!=(g.lift,g.wider,g.higher),
                            (f.a,f.d,f.er,f.g1,f.g2,f.p1,f.n1,f.p2,f.n2,f.w1,f.w2,f.h,f.l)!=
                            (g.a,g.d,g.er,g.g1,g.g2,g.p1,g.n1,g.p2,g.n2,g.w1,g.w2,g.h,g.l)))
            for name in DAY:
                dec=item.decisions[name]
                other=secondary[p].decisions[name]
                target=(dec.status=='ELIGIBLE',dec.target)!=(other.status=='ELIGIBLE',other.target)
                known=address(d,dec.k+1) if dec.k else None
                records[name].append((p,d.isoformat(),dec.probe,dec.k,dec.structural,dec.status,
                                      dec.target,known,dec!=other,target))
    frame=pd.DataFrame(context,columns=['ticker','date',*COLUMNS,*WITNESS])
    money=pd.DataFrame([(p,units[p,'bars'],units[p,'unit_ulp']) for p in PAPERS],
                       columns=['ticker','bars','unit_ulp'])
    return signals,{k:pd.DataFrame(v,columns=LABELS) for k,v in records.items()},frame,money


def recover(context,records):
    """Rebuild the decision evidence only from the published per-role projections."""
    require(list(context)==['ticker','date',*COLUMNS,*WITNESS] and set(records)==set(DAY),'schema')
    keys=['ticker','date']
    for df in records.values():
        require(list(df)==LABELS and df[keys].equals(context[keys]) and
                df.t.equals(context.t) and df.k.equals(df.t),'decision order')
    result={}
    for row in context.itertuples():
        d=pd.Timestamp(row.date).date()
        k=d,row.ticker
        snap=Snapshot(*row[3:3+len(COLUMNS)])
        require(k not in result and row.ticker in PAPERS and TRADE.date()<=d<=END.date()
                and d.weekday()<5,'decision date')
        result[k]=Result(snap,{},tuple(row[3+len(COLUMNS):5+len(COLUMNS)]))
    for name in DAY:
        for record,sample in zip(records[name].itertuples(),result.values()):
            e=Decision(record.rule,record.t,record.k,record.target,0,record.structural)
            require((e.k==0 and pd.isna(record.known)) or (e.k>0 and
                    record.known==address(pd.Timestamp(record.date).date(),e.k+1)), 'snapshot time')
            sample.decisions[name]=e
    for (_,p),item in result.items():
        verify(item,2,p)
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
        if name in self.plans:
            tables['opportunity']=self.plans[name]
        if name=='E_REF':
            tables.update(context=context,units=units)
            for k in NIGHT:
                tables[k]=self.ref[k].copy()
            tables['ledger'][['old_x','x','delta_x','fee']]*=WEIGHT
        return tables,score,dict(book=name,lag=2,weight='2000/2001',cash=balance,
                                 windows=[16,32],due=45)
