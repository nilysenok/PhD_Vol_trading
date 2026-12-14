"""C117 exact signed order statistics from the first source until 17:50 Moscow."""
from fractions import Fraction
import json
import math
import pandas as pd
from c110_source import generate, EVENT_COLUMNS
from c114_votes import EVENTS

EVENING = 'ticker source_id bar end_bar reason stats admitted'.split()
QUOTAS = ((0,1),(-1,10),(1,10))
END = pd.Timedelta(hours=17,minutes=40)
STEP = pd.Timedelta(minutes=10)


def order_totals(prices,volumes,mechanism):
    """For endpoints i,k, sum eligible middle weight via strict-price prefixes."""
    ratios = [v.as_integer_ratio() for v in volumes]
    scale = max(b for a,b in ratios)
    w = [a*(scale//b) for a,b in ratios]
    prefix = {}
    if mechanism!=1:
        for x in set(prices):
            row = [0]
            for p,v in zip(prices,w):
                inside = p<x if mechanism==2 else p>x
                row.append(row[-1]+(v if inside else 0))
            prefix[x] = row
    mass = signed = 0
    for i,left in enumerate(prices):
        for k in range(i+1,len(w)):
            right = prices[k]
            weight = w[i]*w[k]
            if mechanism!=1:
                key = min(left,right) if mechanism==2 else max(left,right)
                weight *= prefix[key][k]-prefix[key][i+1]
            mass += weight
            signed += weight*((right>left)-(right<left))
    denom = scale**(2 if mechanism==1 else 3)
    return Fraction(mass,denom),Fraction(signed,denom)


def statistics(points,q,mechanism):
    prices = [((float(r.high)+float(r.low))+float(r.close))/3 for r in points]
    if not all(map(math.isfinite,prices)):
        raise ValueError('Undefined typical price')
    weights = [float(r.volume) for r in points]
    m,s = order_totals(prices,weights,mechanism)
    stats = dict(M=str(m),S=str(s),bars=[int(r.bar) for r in points],
                 prices=[x.hex() for x in prices],weights=[x.hex() for x in weights])
    accepted = bool(m>0 and s>Fraction(*q)*m)
    reason = 'empty' if not m else ('accepted' if accepted else 'rejected')
    return json.dumps(stats,sort_keys=True,separators=(',',':')),reason,accepted


def resolve(event, native, index, q, mechanism):
    if not event.admission_ready:
        return -1,event.reason,'',False
    at = event.signal_date+END
    stop = index.get(at)
    if stop is None:
        return -1,'missing','',False
    last = native.iloc[stop]
    if last.volume==0:
        return int(last.bar),'zero','',False
    start = index[event.signal_start]
    points = [r for r in native.iloc[start:stop+1].itertuples() if r.volume>0]
    if len(points)<(2 if mechanism==1 else 3):
        return int(last.bar),'short','',False
    stats,reason,admitted = statistics(points,q,mechanism)
    return int(last.bar),reason,stats,admitted


def screen(contexts,name,q,damage):
    sources,admissions,events = [],[],[]
    strategy = name[5:7]
    for ticker,ctx in contexts.items():
        native = ctx['standard']
        frame = generate(ctx,strategy)['events']
        sources.append(frame)
        index = {x:i for i,x in enumerate(native.vremya)}
        for e in frame.itertuples():
            start = e.signal_date+END
            when = start+STEP
            if damage and (when>damage[0] or (when==damage[0] and not damage[1])):
                continue
            end,reason,stats,accepted = resolve(e,native,index,q,int(name[-1]))
            admissions.append((ticker,e.source_id,e.bar,end,reason,stats,accepted))
            if accepted:
                sid = f'C117|{strategy}|{ticker}|{when.isoformat()}|{name}|{q[0]}/{q[1]}'
                events.append((ticker,sid,strategy,end,start,when,e.signal_date,True,e.Q0,e.L_star,'ready'))
    return dict(sources=pd.concat([x for x in sources if len(x)] or sources[:1],ignore_index=True),
        evening=pd.DataFrame(admissions,columns=EVENING),events=pd.DataFrame(events,columns=EVENTS))
