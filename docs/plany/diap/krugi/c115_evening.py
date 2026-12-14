"""C115 exact volume shares from the first source until 17:50 Moscow."""
from fractions import Fraction
import json
import math
import pandas as pd
from c110_source import generate, EVENT_COLUMNS
from c114_votes import EVENTS

EVENING = 'ticker source_id bar end_bar reason stats admitted'.split()
QUOTAS = ((3,5),(1,2),(7,10))
END = pd.Timedelta(hours=17,minutes=40)
STEP = pd.Timedelta(minutes=10)


def statistics(points, close, threshold, q):
    prices = [((float(r.high)+float(r.low))+float(r.close))/3 for r in points]
    if not all(map(math.isfinite,prices)):
        raise ValueError('Undefined typical price')
    ratios = [float(r.volume).as_integer_ratio() for r in points]
    scale = max(b for a,b in ratios)
    weights = [a*(scale//b) for a,b in ratios]
    cut = len(weights)//2
    v = sum(weights)
    f = sum(weights[:cut])
    g = v-f
    d = sum(w for p,w in zip(prices,weights) if p<close)
    low = sum(w for p,w in zip(prices,weights) if p<threshold)
    pairs = sum(weights[i]*weights[j] for i in range(cut) for j in range(cut,len(weights))
                if prices[i]<prices[j])
    u,z = q
    predicates = (d*z>u*v, pairs*z>u*f*g, low*z>u*v and close>threshold)
    stats = {k:str(Fraction(x,scale)) for k,x in zip('VFGDL',(v,f,g,d,low))}
    stats.update(P=str(Fraction(pairs,scale*scale)),bars=[int(r.bar) for r in points],
                 prices=[x.hex() for x in prices])
    return json.dumps(stats,sort_keys=True,separators=(',',':')),predicates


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
    if len(points)<2:
        return int(last.bar),'short','',False
    stats,flags = statistics(points,float(last.close),event.L_star,q)
    admitted = flags[mechanism-1]
    return int(last.bar),'accepted' if admitted else 'rejected',stats,admitted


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
                sid = f'C115|{strategy}|{ticker}|{when.isoformat()}|{name}|{q[0]}/{q[1]}'
                events.append((ticker,sid,strategy,end,start,when,e.signal_date,True,e.Q0,e.L_star,'ready'))
    return dict(sources=pd.concat([x for x in sources if len(x)] or sources[:1],ignore_index=True),
        evening=pd.DataFrame(admissions,columns=EVENING),events=pd.DataFrame(events,columns=EVENTS))
