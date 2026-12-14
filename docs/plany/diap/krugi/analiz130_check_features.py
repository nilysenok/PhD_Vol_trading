"""C130 saved opportunity counts and actual fill verification."""
from collections import Counter
import json
from math import fsum

import pandas as pd

from analiz124_effects_check import EPS, require
from analiz128_check_features import cash


def reasons(frame,pivot):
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
    if pivot:
        require(frame['evening'].empty,'unexpected C118 signals')
    else:
        expected = {(r.ticker,pd.Timestamp(r.day)) for r in frame['evening'].itertuples() if r.admitted}
        require(expected=={(t,d) for t,d,q in signals if q=='e'},'evening events')
    return counts,signals,entries,source


def stage(days,detail):
    inside = []
    for t,g in days.groupby('ticker'):
        x = detail['drawdowns'][t]
        keep = (g.den>pd.Timestamp(x['start'])) & (g.den<=pd.Timestamp(x['end']))
        inside.extend(zip(g.loc[keep,'vhody'],g.loc[keep,'net']))
    portions = [fsum(v for n,v in inside if bool(n)==flag) for flag in (True,False)]
    require(abs(fsum(portions)-fsum(r['dd'] for r in detail['drawdowns'].values()))<=EPS,'DD stages')
    return portions


def skew(peers):
    names = [t for t,_,_ in peers]
    require(len(names)>=9 and names==sorted(set(names)),'peer set')
    shares = [float.fromhex(v) for _,v,_ in peers]
    require(all(0<=v<=1 for v in shares),'peer share')
    rich = fsum(shares)/len(shares)>.5
    major = sum(r[2] for r in peers)*2>len(peers)
    return 'skew/'+str(int(rich))+'/'+str(int(major))


def flow(info):
    up,down = info['up'],info['down']
    def sign(a,b):
        return str(int(a>b)-int(a<b))
    return 'flow/'+sign(up[0],down[0])+'/'+sign(float.fromhex(up[1]),float.fromhex(down[1]))


def actions(name,frame,data,detail,days):
    pivot = 'S5' in name and name!='REF118-S5'
    detail['reasons'],signals,entries,source = reasons(frame,pivot)
    features = detail['features'] = {}
    cash(data,frame,days,entries,source,features)
    if name in ('REF118-S5','S5-1'):
        features['dd_stage'] = stage(days,detail)
    kind = 'e' if 'S5' in name else 'd'
    minute = 1070 if kind=='e' else 780
    data['new'] = {k for k,v in data['fills'].items() if v[0]==kind}
    data['signal'] = {(t,d) for (t,d,q) in signals if q==kind and d.year>=2015}
    data['evening'] = {(t,d) for (t,d,q) in signals if q=='e' and d.year>=2015}
    require(data['new']<=data['signal'],'purchase without signal')
    if name=='S6-2':
        batches = Counter(d for t,d in data['new'])
        features.update(Counter(f'batch/{n}' for n in batches.values()))
    busy = set()
    times = {}
    for ticker,g in frame['positions'].groupby('ticker'):
        at = pd.DatetimeIndex(g.vremya)
        require(at.is_unique and at.is_monotonic_increasing,'bar order')
        times[ticker] = at
        # After the last completed bar, prior to the simultaneous open.
        active = (g.position!=0).to_numpy()
        cutoff = at.normalize()+pd.Timedelta(minutes=minute)
        occupied = at[(at+pd.Timedelta(minutes=10)<=cutoff) & active].normalize()
        busy.update((ticker,d) for d in occupied.unique())
    for tr in data['trades'].itertuples():
        if pd.notna(tr.vyhod) and tr.vyhod<tr.vyhod.normalize()+pd.Timedelta(minutes=minute):
            busy.add((tr.ticker,tr.vyhod.normalize()))
    data['busy'] = busy
    require(not data['new']&busy,'buy on occupied day')
    for k in data['signal']:
        reason = signals[k+(kind,)]
        require((k in busy)==(reason=='occupied_or_closed_day'),'availability vs saved decision')
    if name.startswith('REF118'):
        return
    seen,authorized,counts = set(),set(),Counter()
    for r in frame['audit'].itertuples():
        require(r.kind==('pivot' if pivot else 'day'),'audit type')
        stamp = times[r.ticker][r.bar]
        d = stamp.normalize()
        if d.year<2015:
            continue
        require(stamp==d+pd.Timedelta(minutes=minute-10),'source bar')
        k = (r.ticker,d)
        require(k not in seen,'duplicate observation')
        seen.add(k)
        info = json.loads(r.detail)
        if not info['yes']:
            continue
        authorized.add(k)
        if name=='ORDER-S6':
            counts[flow(info)] += 1
        if name=='DISCOUNT-S6':
            require(r.ticker not in [p[0] for p in info['peers']],'self vote')
            counts[skew(info['peers'])] += 1
    require(authorized==data['signal'],'audit signals')
    features.update(counts)
