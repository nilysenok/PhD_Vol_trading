"""Composition, support and risk overlap derived from immutable executed books."""
from collections import defaultdict
from itertools import combinations
from math import fsum
import numpy as np
import pandas as pd
from candidate.numbers import family,near
from study.summary import PART,DAY,stack,NAMES,BASE,require
from study.support import PAIRS,change,combine,market,earlier,test
from revision_market_author import pair_stat,merge_intervals,overlap
from revision_market_check_pairs import stats,merged
from r05_adapter import END
from peer05_engine import DAY_BOOKS

EXTRA = [('AD','AI'),('C','CM'),('CM','AI')]
SETS = [(p+a,p+b) for p in ('','E_') for a,b in list(PAIRS.items())+EXTRA]
SETS += [('E_'+k,'E_REF') for k in DAY_BOOKS]+[('E_'+k,k) for k in DAY_BOOKS]


def simultaneous(a,b,dates):
    """Sweep half-open spans as sorted changes, grouping coincident opens and closes."""
    steps = defaultdict(lambda:[0,0])
    for n,intervals in enumerate((a,b)):
        for begin,end in intervals:
            steps[begin][n] += 1
            steps[end][n] -= 1
    result = set()
    live = [0,0]
    prev = None
    for now in sorted(steps):
        if all(live):
            begin = dates.searchsorted(prev.normalize())
            finish = dates.searchsorted(now.ceil('D'))
            result.update(str(x.date()) for x in dates[begin:finish])
        for k in range(2):
            live[k] += steps[now][k]
        prev = now
    return result


def joint(role,series,trades):
    dates = series[BASE].index
    ticks = pd.DatetimeIndex(pd.to_datetime(dates))
    peer = role=='independent'
    spans = {k:(merged if peer else merge_intervals)(v) for k,v in trades.items()}
    terms = []
    for a,b in combinations(NAMES,2):
        x,y = series[a],series[b]
        require(x.index.equals(y.index),'unequal dates')
        risky = simultaneous(spans[a],spans[b],ticks) if peer else overlap(spans[a],spans[b])
        masks = {'calendar':np.ones(len(x),bool),'active':(x.active & y.active).to_numpy(),
                 'overlap':dates.isin(risky)}
        for part in PART:
            periods = (dates<'2019') if part=='R1' else (dates>='2019' if part=='R2' else dates>'')
            for basis,mask in masks.items():
                take = periods&mask
                v,w = x.net.to_numpy()[take],y.net.to_numpy()[take]
                n,cov,corr,loss = (stats if peer else pair_stat)(v,w)
                if n and (np.ptp(v)==0 or np.ptp(w)==0):
                    corr = None
                terms.append((a,b,part,basis,n,cov,corr,loss,fsum(v[(v<0)&(w<0)]),
                              fsum(w[(v<0)&(w<0)])))
    return pd.DataFrame(terms,columns='a b part basis n cov corr joint_losses loss_a loss_b'.split())


def effects(kept,port,clocks,trades,annual,by_ticker,role):
    panel = defaultdict(list)
    def add(key,df,**kwargs):
        panel[key].append(df.assign(**kwargs))
    add('risk',joint(role,port,trades))
    for a,b in SETS:
        ab = change(kept,a,b)
        add('moves',ab,a=a,b=b)
        p,q = port[a],port[b]
        c = clocks[a].set_index('part')-clocks[b].set_index('part')
        total = fsum(p.net-q.net)
        near(fsum(ab.net),total)
        near(fsum(c.net),total)
        for k in PART:
            subset = p.index>'' if k=='R' else ((p.index<'2019')==(k=='R1'))
            flow = {col:fsum((p[col]-q[col]).loc[subset]) for col in DAY}
            gross = flow['gn']+flow['gi']+flow['b']+flow['dv']
            near(gross-flow['fee'],flow['net'])
            near(flow['net']-flow['rf'],flow['xs'])
            change_k = c.sum() if k=='R' else c.loc[k]
            net = flow['net']
            near(net,change_k.net)
            row = dict(part=k,gross=gross,k=change_k.k,reduced=change_k.reduced,
                transfer=change_k.carry_net,entry_net=change_k.entry_net,
                clean=net-flow['forced']-flow['open_day'],**flow)
            row.update(joint=int((p.active&q.active&subset).sum()),idle=int((~p.active&q.active&subset).sum()),
                       alone=int((p.active&~q.active&subset).sum()))
            add('differences',pd.DataFrame([row]),a=a,b=b)
    for book in DAY_BOOKS:
        rebuilt = combine(kept,book)
        near(fsum(rebuilt.net),fsum(port['E_'+book].net-port[book].net-port['E_REF'].net))
        add('composition',rebuilt,book=book)
    for prefix in ('','E_'):
        add('known_market',market(kept,prefix),book=prefix+'C')
        prices = earlier(kept,prefix)
        add('delay',prices,book=prefix+'AD')
        for idea,control in PAIRS.items():
            a,b = prefix+idea,prefix+control
            x,y = by_ticker[a],by_ticker[b]
            require(x[['year','t']].equals(y[['year','t']]),'ticker-year axis')
            diff = x[['year','t']].copy()
            diff['part'] = np.where(diff.year<'2019','R1','R2')
            for field in ('net','xs'):
                diff[field] = x[field]-y[field]
            for key,df in test(kept,prefix,idea,diff).items():
                add(key,df,book=a)
    counts = annual['A']['counts']
    require(all(v['counts']==counts for v in annual.values()),'dates')
    deltas = [[a-b for a,b in zip(annual[p]['annual'],annual[q]['annual'])] for p,q in PAIRS.items()]
    for group in (False,True):
        signed = family(deltas,counts,group)
        add('maxT',pd.DataFrame(dict(book=list(PAIRS),**signed)))
    return {k:stack(rows) for k,rows in panel.items()}
