"""Common-state controls. Inputs are saved requests, trades and planned observations."""
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
import math

import pandas as pd

from candidate.features import PAIRS
from candidate.support import Case,both
from capital05_money import WEIGHT
from r05_adapter import require

RANGES = ('R1','R2')
DENIED = dict(A='NO_HOLD',B='NO_FAILURE',C='SIMULTANEOUS')


def part(d):
    require('2015-01-01'<=d<='2021-12-30','date range')
    return 'R1' if d<'2019-01-01' else 'R2'


def positions(book):
    """Accepted fills only. Failed day bookings are released before the next date."""
    orders = {}
    busy = defaultdict(list)
    trades = {(t.ticker,t.vhod):t for t in book['trades'].itertuples()}
    require(len(trades)==len(book['trades']),'duplicate trades')
    for item in book['requests'].itertuples():
        key = item.ticker,item.known.date().isoformat(),item.night
        require(key not in orders,'duplicate order')
        trade = None
        if pd.notna(item.entry):
            trade = trades.pop((item.ticker,item.entry))
            require(trade.vyhod==item.exit or pd.isna(item.exit) and pd.isna(trade.vyhod),'execution clocks')
            until = datetime.max if pd.isna(trade.vyhod) else trade.vyhod.to_pydatetime()
            busy[item.ticker].append((item.known.to_pydatetime(),until))
        orders[key] = item,trade
    require(not trades,'missing order')
    return orders,{p:sorted(steps) for p,steps in busy.items()}


def blocked(cache,p,known):
    spans = cache.get(p,[])
    t = known.to_pydatetime()
    i = bisect_left(spans,(t,))
    return i>0 and spans[i-1][1]>=t


def digest(idea,candidate,control,combined=False):
    """Price, gaps, held positions and t=4 are distinct from a failed trading condition."""
    left,held = positions(candidate)
    right,_ = positions(control)
    events = candidate['opportunity']
    baseline = control['opportunity']
    require(idea in PAIRS and events[['date','ticker']].equals(baseline[['date','ticker']]) and
            not events.duplicated(['date','ticker']).any(),'ledger address')
    samples = {r:[] for r in RANGES}
    summary = {r:Counter() for r in RANGES}
    special = {r:[] for r in RANGES}
    def category(a,b,r):
        key = a.ticker,a.date,False
        if b.rule!='ELIGIBLE':
            require(a.rule!='ELIGIBLE' and key not in left and key not in right,'unmatched eligibility')
            return 'BASE_'+b.rule
        require(a.t==b.t and a.known==b.known and a.k==b.k,'decision mismatch')
        source,trade = right[key]
        require(source.known==b.known,'wrong control time')
        if trade is None:
            return 'CONTROL_'+source.result
        eligible = a.rule=='ELIGIBLE'
        if eligible:
            order,match = left[key]
            if match is None:
                return 'CENTRE_'+order.result
            require(order.entry==source.entry and
                    (order.exit==source.exit or pd.isna(order.exit) and pd.isna(source.exit))
                    and match.cena_vhoda==trade.cena_vhoda,'shared path')
        else:
            require(key not in left and a.rule==DENIED[idea],'unknown suppression')
        if a.structural:
            require(idea=='C' and a.t==4 and not eligible,'structural')
            special[r].append(float(trade.rezultat))
            return 'T4'
        if blocked(held,a.ticker,a.known):
            return 'PRIOR_POSITION'
        require(a.depth in (1,2,3,4) and (idea!='C' or a.breadth>0 and a.amplitude>0)
                and (idea!='B' or a.gap in (-1,0,1)),'incomplete stratum')
        sample = Case(a.date,a.ticker,a.t,(a.depth,a.gap,a.breadth,a.amplitude),eligible,
                      float(trade.rezultat)/WEIGHT)
        samples[r].append(sample)
        return 'ACCEPT' if eligible else 'EXCLUDE'
    for a,b in zip(events.itertuples(),baseline.itertuples()):
        r = part(a.date)
        summary[r][category(a,b,r)] += 1
    stored = {}
    for r in RANGES:
        coverage = both(samples[r])
        additions = dict(gain=[],loss=[])
        if combined:
            for key in left.keys() | right.keys():
                if part(key[1])!=r:
                    continue
                x,y = left.get(key,(None,None))[1],right.get(key,(None,None))[1]
                if (x is None)!=(y is None):
                    additions['loss' if x is None else 'gain'].append(key)
                if x is not None and y is not None:
                    require(x.vhod==y.vhod,'same route, changed price')
        changes = {name:dict(n=len(keys),dates=len({k[1] for k in keys}),
                             tickers=len({k[0] for k in keys})) for name,keys in additions.items()}
        enough = all(v['dates']>=20 and v['tickers']>=5 for v in changes.values())
        stored[r] = dict(coverage=coverage,flow=dict(summary[r]),structural_net=math.fsum(special[r])/17,
                         changes=changes if combined else None,
                         replacement=('SUPPORTED' if enough else 'INSUFFICIENT') if combined else None)
    return stored


def auxiliary(center,cm):
    """Known nonpositive current market is a separate class, never matched to positives."""
    a,b = center['opportunity'],cm['opportunity']
    require(a[['ticker','date']].equals(b[['ticker','date']]),'unmatched day')
    left,held = positions(center)
    right,_ = positions(cm)
    groups = defaultdict(list)
    for x,y in zip(a.itertuples(),b.itertuples()):
        if y.rule!='ELIGIBLE':
            continue
        key = x.ticker,x.date,False
        control,trade = right[key]
        if trade is None or blocked(held,x.ticker,x.known):
            continue
        if x.structural:
            label = 'STRUCTURAL'
        elif x.rule=='NO_CURRENT':
            require(y.breadth==0,'nonpositive interval')
            label = 'NO_CURRENT'
        elif x.rule=='SIMULTANEOUS':
            label = 'SIMULTANEOUS'
        else:
            require(x.rule=='ELIGIBLE' and x.m<x.t and y.breadth>0 and
                    left[key][0].entry==control.entry,'earlier match')
            label = 'EARLIER'
        groups[part(x.date),label].append((x.date,x.ticker,float(trade.rezultat)))
    out = {}
    for r in RANGES:
        out[r] = {}
        for label in ('STRUCTURAL','NO_CURRENT','SIMULTANEOUS','EARLIER'):
            rows = groups[r,label]
            out[r][label] = dict(n=len(rows),dates=len({q[0] for q in rows}),tickers=len({q[1] for q in rows}),
                                 net=math.fsum(q[2] for q in rows)/17)
        ok = all(out[r][k]['dates']>=20 and out[r][k]['tickers']>=5 for k in ('NO_CURRENT','EARLIER'))
        out[r]['coverage'] = 'SUPPORTED' if ok else 'INSUFFICIENT'
    return out


def timing(ad,ai):
    a,b = ad['opportunity'],ai['opportunity']
    require(a[['ticker','date']].equals(b[['ticker','date']]),'unmatched delay')
    x,y = positions(ad)[0],positions(ai)[0]
    changes,contributions = defaultdict(Counter),defaultdict(list)
    for u,v in zip(a.itertuples(),b.itertuples()):
        if not v.t:
            continue
        require(v.t==u.t,'shifted first breach')
        r = part(u.date)
        key = u.ticker,u.date,False
        q,t = x.get(key,(None,None))
        s,w = y.get(key,(None,None))
        if t is not None and w is not None:
            require(t.vhod>w.vhod and t.vyhod==w.vyhod,'different liquidation')
            why = 'PRICE'
            gain = WEIGHT*math.log(w.cena_vhoda/t.cena_vhoda)
            require(abs(t.rezultat-w.rezultat-gain)<2.e-12,'entry price bridge')
            contributions[r].append(gain)
        elif q is None:
            why = u.rule
        elif w is None:
            why = 'AI_'+(s.result if s else v.rule)
        else:
            why = 'AD_'+q.result
        changes[r][why]+=1
    return {r:dict(counts=dict(changes[r]),timing_net=math.fsum(contributions[r])/17) for r in RANGES}
