"""Independent C128 attribution from already published events, audits and fills."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import fsum

import pandas as pd

from analiz124_effects_check import EPS, require

PAIRS = ('S5-2','REVERSE-S5','NEUTRAL-S5')
MEMORY = ('S5-1','LOSS-S5')


def reasons(frame):
    events,dec,orders,ledger = [frame[k] for k in ('events','decisions','orders','ledger')]
    source = {r.source_id:r for r in events.itertuples()}
    by_source = {r.source_id:r for r in dec.itertuples()}
    require(len(source)==len(events)==len(dec) and source.keys()==by_source.keys(),'event linkage')
    accepted = {s for s,r in by_source.items() if r.selected}
    require(set(orders.source_id)==accepted and orders.source_id.is_unique,'order linkage')
    filled = set(orders.loc[orders.status=='filled','source_id'])
    entries = {(r.ticker,r.timestamp):r.source_id for r in ledger.itertuples() if r.reason=='entry'}
    require(set(entries.values())==filled and len(entries)==len(filled)==(ledger.reason=='entry').sum(),'fills')
    counts = {str(y):{k:Counter() for k in ('evening','decisions','orders','ledger')} for y in range(2015,2022)}
    for tab in ('evening','decisions','orders','ledger'):
        for r in frame[tab].itertuples():
            when = source[r.source_id].signal_date if tab=='orders' else getattr(
                r,{'ledger':'timestamp','decisions':'decision_time','evening':'day'}[tab])
            y = str(pd.Timestamp(when).year)
            if y!='2014':
                counts[y][tab][r.status if tab=='orders' else r.reason] += 1
    signals = {}
    for s,r in source.items():
        d = pd.Timestamp(r.signal_date)
        typ = 'e' if r.signal_time==d+pd.Timedelta(minutes=1070) else 'd'
        k = (r.ticker,d,typ)
        require(k not in signals and by_source[s].decision_time==r.signal_time,'decision key')
        signals[k] = by_source[s].reason
    expected = {(r.ticker,pd.Timestamp(r.day)) for r in frame['evening'].itertuples() if r.admitted}
    require(expected=={(t,d) for t,d,q in signals if q=='e'},'evening events')
    return counts,signals,entries,source


def cash(data,frame,days,entries,source,features):
    exits = {(r.ticker,r.timestamp):r.reason for r in frame['ledger'].itertuples() if r.reason!='entry'}
    selected = set(frame['best5_selected'].trade_id)
    money = defaultdict(list)
    calendars = {t:g.sort_values('den').set_index('den') for t,g in days.groupby('ticker')}
    fills = {}
    for tr in data['trades'].itertuples():
        t,d = tr.ticker,tr.vhod.normalize()
        src = source[entries[t,tr.vhod]]
        require(src.ticker==t and pd.Timestamp(src.signal_date)==d and src.signal_time<=tr.vhod,'entry source')
        label = 'e' if src.signal_time==d+pd.Timedelta(minutes=1070) else 'd'
        end = pd.notna(tr.vyhod)
        why = exits[t,tr.vyhod] if end else 'open'
        require(why in ('open','cap') or (why=='vwap' and label=='d'),'unexpected exit')
        part = calendars[t].loc[d:tr.vyhod.normalize() if end else None]
        require(abs(fsum(part.net)-tr.rezultat)<=EPS,'trade mismatch')
        rate,fees = fsum(part.rf),fsum(part.komissiya)
        money['money/'+label+'/'+why].append([tr.rezultat,fees,rate,tr.rest])
        fills[t,d] = (label,tr.vhod,tr.rezultat,tr.rest,tr.rezultat-rate,int(tr.trade_id in selected))
    require(len(fills)==len(entries)==len(data['trades']),'one entry per day')
    require(len(exits)==data['trades'].vyhod.notna().sum(),'sales')
    for key,rows in money.items():
        features[key] = [len(rows),*map(fsum,zip(*rows))]
    for i,series in enumerate([days.net,days.komissiya,days.rf,data['trades'].rest],1):
        require(abs(fsum(series)-fsum(features[k][i] for k in money))<=EPS,'cash totals')
    data['fills'] = fills


def actions(name,frame,data,detail,days):
    detail['reasons'],signals,entries,source = reasons(frame)
    features = detail['features'] = {}
    cash(data,frame,days,entries,source,features)
    paths = {t:g.reset_index(drop=True) for t,g in frame['positions'].groupby('ticker')}
    # Exact occupied bar ends, and sale days, from the financial path.
    data['occupied'] = {t:set(g.loc[g.position!=0,'vremya']) for t,g in paths.items()}
    data['closed'] = {(r.ticker,r.vyhod.normalize()):r.vyhod for r in data['trades'].itertuples()
                      if pd.notna(r.vyhod)}
    data['evening'] = {(t,d):reason for (t,d,q),reason in signals.items()
                       if q=='e' and d.year>=2015 and reason!='occupied_or_closed_day'}
    if name.startswith('REF118'):
        if name=='REF118-S5':
            data['prior'] = {(r.ticker,pd.Timestamp(r.den)):int(r.value) for r in frame['prior'].itertuples()}
        return
    by_sale = {(r.ticker,r.vyhod):r.vhod for r in data['trades'].itertuples() if pd.notna(r.vyhod)}
    price = {t:g.set_index('vremya').open for t,g in paths.items()}
    counts = Counter()
    data.update(memory={},edges={},first={})
    degrees = Counter()
    losers = set()
    for r in frame['audit'].itertuples():
        t = r.ticker
        at = paths[t].at[r.bar,'vremya']
        if at.year<2015:
            continue
        d = at.normalize()
        z = json.loads(r.detail)
        if name in MEMORY:
            require(r.kind=='memory' and (t,d) not in data['memory'],'memory rows')
            age,tag = -1,None
            if z['sale']>=0:
                sold = paths[t].at[z['sale'],'vremya']
                buy = by_sale[t,sold]
                age = (d-sold.normalize()).days
                require(age>0,'past loss')
                tag = (buy.normalize(),price[t].at[buy],sold.normalize())
            blocked = tag is not None and (name=='LOSS-S5' or paths[t].at[r.bar,'close']<tag[1])
            require(blocked==(data['evening'][t,d]=='loss'),'warning gate')
            data['memory'][t,d] = tag
            counts[f"memory/{age}/{data['evening'][t,d]}"] += 1
        elif name in PAIRS:
            u = z['other']
            require(r.kind=='pair' and t<u and (t,u,d) not in data['edges'],'pair order')
            prior = pd.Timestamp(z['day']) if z['day'] else None
            age = (d-prior).days if prior is not None else -1
            require(prior is None or age>0,'pair future')
            a,b = z['left'],z['right']
            conflict = max(a,b)<0 and a!=b
            winner = ''
            if conflict:
                degrees[t,d] += 1
                degrees[u,d] += 1
                winner = t if (a>b)==(name=='S5-2') else u
                if name=='NEUTRAL-S5':
                    winner = min((t,u),key=lambda q:(sha256(f'{d.date()}|{q}'.encode()).digest(),q))
            require(z['winner']==winner,'winner')
            if conflict:
                losers.add((u if winner==t else t,d))
            data['edges'][t,u,d] = (prior,a,b,winner)
            counts[f"pair/{age}/{'y' if conflict else 'n'}"] += 1
        else:
            require(r.kind=='day' and (t,d) not in data['first'],'day event')
            group = tuple(z['group'])
            require(group==tuple(sorted(set(group))) and t not in group,'group')
            data['first'][t,d] = (at,group)
            why = signals.get((t,d,'d'),'none')
            require((why!='none')==(z['status'] in ('immediate','recovery')),'day signal')
            counts[f"day/{len(group)}/{z['status']}/{why}"] += 1
    if name in MEMORY:
        require(data['memory'].keys()==data['evening'].keys(),'memory coverage')
    if name in PAIRS:
        groups = defaultdict(list)
        for (t,d),why in data['evening'].items():
            require(((t,d) in losers)==(why=='conflict'),'conflict decision')
            groups[d].append(t)
            counts[f'degree/{degrees[t,d]}'] += 1
        expect = set()
        for d,tickers in groups.items():
            expect.update((t,u,d) for t,u in combinations(sorted(tickers),2))
            excluded = sum(data['evening'][t,d]=='conflict' for t in tickers)
            counts[f'batch/{len(tickers)}/{excluded}'] += 1
        require(expect==data['edges'].keys(),'pair coverage')
    features.update(counts)
