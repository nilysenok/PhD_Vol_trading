"""One session at a time for two independent evaluators. Decisions exclude future execution."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction

import pandas as pd

from candidate.features import PAIRS, layers, peer_layers
from candidate.projection import FIELDS
from conditional.schedule05 import signal, index, prior, address, Decision
from conditional.independent05 import independent
from peer05_engine import DAY_BOOKS
from r05_adapter import PAPERS, TRADE, END, require


def binary_basis(panel,d,observed,counts):
    """Float64 C105 comparison only. Never feed these alternative decisions to orders."""
    by_key = {(bar.ticker,bar.time):bar for bar in observed}
    second = []
    for p,(left,right) in panel.days.get(d,{}).items():
        for i in range(left,right):
            t = panel.sources[p]['vremya'][i]
            b = by_key.get((p,t))
            if b is None:
                continue
            values = {k:float(panel.markets[p][k][i]) for k in FIELDS}
            counts[p,'bars'] += 1
            counts[p,'unit_ulp'] += sum(float(getattr(b,k))!=value for k,value in values.items())
            second.append(replace(b,**{k:Fraction(value) for k,value in values.items()}))
    require(len(second)==len(observed),'price axis')
    return second


def collect(panel, lag, calendar=None):
    if calendar is None:
        calendar = list(pd.bdate_range(TRADE,END).date)
    require(calendar and calendar==sorted(set(calendar)) and all(
        d.weekday()<5 and TRADE.date()<=d<=END.date() for d in calendar),'planned days')
    author = panel.role=='author'
    stratify = layers if author else peer_layers
    def calculate(rows,d):
        return signal(index(rows),d,lag) if author else independent(rows,d,lag)
    units = Counter()
    prev,before,old = [],[],None
    series = {(p,name):{} for p in PAPERS for name in DAY_BOOKS}
    audit = {k:[] for k in DAY_BOOKS}
    for d in calendar:
        if prior(d)!=old:
            prev = panel.rows(prior(d))
            before = binary_basis(panel,prior(d),prev,units)
        observed = panel.rows(d)
        binary = binary_basis(panel,d,observed,units)
        hist = Counter(b.ticker for b in prev)
        available = {p for p in PAPERS if hist[p]==54}
        current = Counter(b.ticker for b in observed)
        prefix = prev+observed
        if not observed:
            result = {(p,k):Decision('MISSING_PREVIOUS' if k in ('B','BP') and p not in available
                                      else 'MISSING_PREFIX') for k in DAY_BOOKS for p in PAPERS}
            control = result
        else:
            result = calculate(prefix,d)
            control = calculate(before+binary,d)
        tape = index(prefix)
        for p in PAPERS:
            for name in DAY_BOOKS:
                key = (p,name)
                e = result[key]
                if e.status=='ELIGIBLE':
                    series[key][d] = e
                comparison = control[key]!=e
                changed = (e.status=='ELIGIBLE',e.target)!=(control[key].status=='ELIGIBLE',
                                                           control[key].target)
                factors = (-1,-2,-1,-1)
                if name in PAIRS and result[p,PAIRS[name]].status=='ELIGIBLE':
                    if name!='C' or e.probe!=4:
                        factors = stratify(tape,d,p,e.probe,name)
                if name=='CM' and e.status=='ELIGIBLE':
                    factors = stratify(tape,d,p,e.probe,name)
                known = address(d,e.k+1) if e.k else None
                audit[name].append((p,d.isoformat(),e.probe,e.k,e.first_market,e.structural,
                    e.status,e.target,known,p in available,len(available-{p})==16,current[p],
                    comparison,changed,*factors))
        old,prev,before = d,observed,binary
    fields = ('ticker date t k m structural rule target known own_full peers_full slots '
              'diff_signal diff_target depth gap breadth amplitude').split()
    frames = {name:pd.DataFrame(rows,columns=fields) for name,rows in audit.items()}
    return series,frames,{p:{k:units[p,k] for k in ('bars','unit_ulp')} for p in PAPERS}
