"""Accounting for actual books, overlap, timing and the original family of three tests."""
from collections import defaultdict
from itertools import combinations
from math import fsum,log
import numpy as np
import pandas as pd

from candidate.numbers import family,near
from candidate.agreement import positions,part
from study.summary import PART,DAY,stack,BASE,require
from study.support import change,combine
from study.relationships import simultaneous
from s504.schema import NAMES,DAY as DAY_BOOKS
from s504.coverage import MONEY
from study04.flow import reduce
from revision_market_author import pair_stat,merge_intervals,overlap
from revision_market_check_pairs import stats,merged

PAIRS = dict(A='AT',B='BI',C='CX')
SETS = list(MONEY)
SETS += [('E_'+k,'E_REF') for k in DAY_BOOKS if k not in PAIRS]
SETS += [('E_'+k,k) for k in DAY_BOOKS]
SETS += [(p+x,p+y) for p in ('','E_') for x,y in combinations('ABC',2)]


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


def effects(kept,port,clocks,trades,annual,by_ticker,role,signals,attempts,traces):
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
    add('intersections',intersections(kept,port))
    counts = annual['A']['counts']
    require(all(v['counts']==counts for v in annual.values()),'dates')
    deltas = [[a-b for a,b in zip(annual[p]['annual'],annual[q]['annual'])] for p,q in PAIRS.items()]
    for group in (False,True):
        signed = family(deltas,counts,group)
        add('maxT',pd.DataFrame(dict(book=list(PAIRS),**adjust(signed,attempts))))
    result={k:stack(rows) for k,rows in panel.items()}
    result.update(reduce(by_ticker,kept,signals,traces))
    return result


def adjust(signed,attempts):
    size=signed['masks']
    require(size in (16,128) and len(signed['n'])==len(signed['nmax'])==3,'incomplete family')
    raw=signed['n']
    order=sorted(range(3),key=raw.__getitem__)
    holm=[None]*3
    prev=0
    for j,k in enumerate(order):
        require(0<raw[k]<=signed['nmax'][k]<=size,'mask counts')
        prev=min(size,max(prev,(3-j)*raw[k]))
        holm[k]=prev/size
    guard=[None if attempts is None else min(1.,attempts*k/size) for k in raw]
    return dict(signed,holm=holm,attempts=attempts,guard=guard)


def intersections(books,port):
    """Same stock and decision date for fills, versus financial date for joint loss."""
    out=[]
    for prefix in ('','E_'):
        names=[prefix+k for k in PAIRS]
        fills={name:{k:t for k,(_,t) in positions(books[name])[0].items() if t} for name in names}
        for group in [*combinations(names,2),tuple(names)]:
            keys=set.intersection(*(set(fills[k]) for k in group))
            view=pd.concat([port[k].net.rename(k) for k in group],axis=1)
            require(view.notna().all().all(),'joint calendar')
            for region in ('R1','R2'):
                loss=view[(view.index<'2019')==(region=='R1')]
                loss=loss[(loss<0).all(axis=1)]
                for night in ([False,True] if prefix else [False]):
                    choose=sorted(k for k in keys if part(k[1])==region and k[2]==night)
                    for key in choose:
                        require(len({fills[k][key].vhod for k in group})==1,'different common open')
                    for k in group:
                        out.append(dict(group='+'.join(group),part=region,night=night,book=k,n=len(choose),
                            dates=len({q[1] for q in choose}),tickers=len({q[0] for q in choose}),
                            net=fsum(fills[k][q].rezultat for q in choose)/17,
                            negative=sum(all(fills[m][q].rezultat<0 for m in group) for q in choose),
                            joint_loss_dates=len(loss) if not night else None,
                            joint_loss=fsum(loss[k]) if not night else None))
    return pd.DataFrame(out)


def delay(tables):
    bins=defaultdict(list)
    q=tables['requests']
    q=q.loc[~q.night.astype(bool)]
    if not q.empty:
        frame=tables['positions'].set_index(['ticker','vremya'])
        require(frame.index.is_unique,'price index')
        for r in q.itertuples():
            d=part(r.known.date().isoformat())
            tick=pd.Timedelta(minutes=10)
            key=r.ticker,r.known-tick
            require(key in frame.index and r.target==r.known+tick,'lag control')
            ref=frame.at[key,'close']
            price=None
            if pd.notna(r.entry):
                require(r.entry==r.target,'delay status')
                price=log(frame.at[(r.ticker,r.entry),'open']/ref)
            status='NOT_FILLED'
            if pd.notna(r.entry):
                require(r.due==r.known.normalize()+104*tick,'sale slot')
                status=release(r.due,r.exit)
            t=int((r.known-r.known.normalize())//tick)-60
            require(t in (16,32),'window address')
            bins[d,t,r.result,status].append((r.known.date(),r.ticker,price))
    rows=[]
    for (d,t,k,status),g in sorted(bins.items()):
        paid=[q[2] for q in g if q[2] is not None]
        rows.append((d,t,k,status,len(g),len({x[0] for x in g}),len({x[1] for x in g}),len(paid),
                     fsum(paid) if paid else None,fsum(paid)/len(paid) if paid else None))
    return pd.DataFrame(rows,columns='part t reason sale n dates tickers paid logsum mean'.split())


def release(due,exit_time):
    if pd.isna(exit_time):
        return 'RIGHT_EDGE'
    require(due<=exit_time,'early sale')
    if exit_time.date()>due.date():
        return 'NEXT_DATE'
    if exit_time==due:
        return 'ON_TIME'
    minutes=int((exit_time-due).total_seconds()//60)
    if minutes in (10,20,30):
        return {10:'AT_1730',20:'AT_1740',30:'AT_1750'}[minutes]
    require(minutes>30,'unexpected release time')
    return 'AFTER_NIGHT_DECISION'
