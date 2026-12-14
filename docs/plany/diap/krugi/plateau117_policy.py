"""Only saved inputs and witnesses. No signals, orders or callbacks generated."""
import json
from fractions import Fraction
import numpy as np
import pandas as pd
from c113_saved_policy import fill_links, link_intent


def require(ok, label):
    if not ok:
        raise ValueError('C117 saved '+label)


def mass(part,text,mechanism,q):
    from itertools import combinations
    payload = json.loads(text)
    require(json.dumps(payload,sort_keys=True,separators=(',',':'))==text,'canonical stats')
    require(set(payload)=={'bars','prices','weights','M','S'},'statistic inventory')
    require(all(type(i)==int for i in payload['bars']) and payload['bars']==part.bar.tolist(),'bar links')
    p = ((part.high+part.low)+part.close).to_numpy(float)/3.
    require(np.isfinite(p).all() and payload['prices']==[x.hex() for x in p],'typical prices')
    v = [float(x) for x in part.volume]
    require(payload['weights']==[x.hex() for x in v],'exact volume')
    scale = max(x.as_integer_ratio()[1] for x in v)
    w = [int(Fraction.from_float(x)*scale) for x in v]
    power = 2 if mechanism==1 else 3
    total = up = down = 0
    values = p.tolist()
    for indexes in combinations(range(len(v)),power):
        i,k = indexes[0],indexes[-1]
        weight = w[i]*w[k]
        if power==3:
            j = indexes[1]
            inside = values[i]>values[j]<values[k] if mechanism==2 else values[i]<values[j]>values[k]
            if not inside:
                continue
            weight *= w[j]
        total += weight
        if values[i]<values[k]:
            up += weight
        elif values[i]>values[k]:
            down += weight
    require(payload['M']==str(Fraction(total,scale**power)),'exact mass')
    require(payload['S']==str(Fraction(up-down,scale**power)),'signed mass')
    return total>0 and 10*(up-down)>q*total, total==0


def audit_evening(tables, raw, name,q):
    sources,evening,events = (tables[k] for k in ('sources','evening','events'))
    require(len(sources)==len(evening) and not evening.source_id.duplicated().any(),'all sources')
    decisions = {r.source_id:r for r in evening.itertuples()}
    by_key = {r.source_id:r for r in events.itertuples()}
    used = set()
    for ticker,frame in raw.items():
        when = pd.DatetimeIndex(frame.vremya)
        for source in sources[sources.ticker==ticker].itertuples():
            r = decisions[source.source_id]
            require(r.ticker==ticker and r.bar==source.bar and type(r.admitted)==bool,'source link')
            start = source.signal_date+pd.Timedelta(minutes=1060)
            end,reason,eligible = -1,source.reason,False
            if source.admission_ready:
                end = when.get_indexer([start])[0]
                if end<0:
                    reason = 'missing'
                elif frame.volume.iat[end]==0:
                    reason = 'zero'
                else:
                    part = frame.iloc[source.bar:end+1]
                    hits = part[part.volume>0]
                    if len(hits)<(2 if name[-1]=='1' else 3):
                        reason = 'short'
                    else:
                        eligible,empty = mass(hits,r.stats,int(name[-1]),q)
                        reason = 'empty' if empty else ('accepted' if eligible else 'rejected')
            if reason not in ('accepted','rejected','empty'):
                require(r.stats=='','stats before complete sample')
            require((r.end_bar,r.reason,r.admitted)==(end,reason,eligible),'evening outcome')
            if eligible:
                at = start+pd.Timedelta(minutes=10)
                key = f'C117|{name[5:7]}|{ticker}|{at.isoformat()}|{name}|{q}/10'
                require(key in by_key,'missing admitted event')
                event = by_key[key]
                require((event.ticker,event.bar,event.signal_start,event.signal_time,event.signal_date,
                         event.Q0,event.L_star,event.strategy,event.reason)==
                        (ticker,end,start,at,source.signal_date,source.Q0,source.L_star,name[5:7],'ready')
                        and event.admission_ready is True,'admitted event')
                used.add(key)
    require(len(used)==len(events),'extra event')


def verify_policy(tables, meta, raw, name,q):
    strategy = name[5:7]
    require(meta['policy_id']==name and meta['q']==[q,10] and q in (-1,1),'policy')
    events,decisions,ledger = (tables[k] for k in ('events','decisions','ledger'))
    audit_evening(tables,raw,name,q)
    require(len(events)==len(decisions) and not decisions.source_id.duplicated().any(),'decision count')
    require(set(ledger.ticker)<=set(raw),'foreign ledger')
    by_id = {r.source_id:r for r in decisions.itertuples()}
    cancelled = set()
    for ticker,frame in raw.items():
        fills = fill_links(frame,ledger[ledger.ticker==ticker])
        exited = {k.timestamp.normalize():k.bar for k in fills.values() if not k.x}
        times,linked = pd.DatetimeIndex(frame.vremya),set()
        for event in events[events.ticker==ticker].itertuples():
            r = by_id[event.source_id]
            free = frame.position.iat[event.bar]==0 and exited.get(event.signal_date,len(frame))>event.bar
            reason = 'warmup' if event.signal_date.year<2015 else ('selected' if free else 'occupied_or_closed_day')
            require((r.ticker,r.bar,r.decision_time,r.action,r.reason)==
                    (ticker,event.bar,event.signal_time,'source',reason) and type(r.selected)==bool
                    and r.selected==(reason=='selected'),'decision')
            if r.selected:
                link_intent(event,frame,times,fills,linked,strategy)
                i = event.bar+1
                if i<len(frame) and (i not in fills or fills[i].source_id!=event.source_id):
                    cancelled.add((ticker,event.source_id,i,times[i],'fill_guard'))
        require(linked==set(fills),'unlinked ledger')
    cols = ['ticker','source_id','bar','timestamp','reason']
    actual = tables['cancellations'][cols]
    require(len(actual)==len(cancelled) and set(actual.itertuples(index=False,name=None))==cancelled,
            'cancelled orders')
