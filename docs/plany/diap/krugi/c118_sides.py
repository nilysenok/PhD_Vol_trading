"""C118 preserve every raw crossing, filter before linking the next typical price."""
import json
from fractions import Fraction
import numpy as np
import pandas as pd
from c114_votes import EVENTS

CROSSES = 'ticker bar direction level typical weight ready volume_ok qualified'.split()
EVENING = 'ticker day end_bar reason stats admitted'.split()
END = pd.Timedelta(minutes=1060)
STEP = pd.Timedelta(minutes=10)


def crossings(ctx,strategy,offset):
    b = ctx['standard']
    days = ctx['source_days']
    up = b['cross_'+strategy]
    if strategy=='S5':
        pivot = ((days.high+days.low)+days.close)/3.
        lower = (days.low-2*(days.high-pivot)).shift().reindex(b.den).to_numpy()
        upper = b.R3.to_numpy()
        down = (b.close<lower)&(b.close.shift()>=lower)
    else:
        upper = (b.Wstd+.6*b.A14).to_numpy()
        lower = (b.Wstd-.6*b.A14).to_numpy()
        zone = b.close<=lower
        down = zone&~zone.shift(fill_value=True)
    if np.isinf(lower).any() or np.isinf(upper).any():
        raise ValueError('Undefined or conflicting C118 directions')
    end = 1070 if strategy=='S5' else 1020
    use = (up|down)&(b.minute>=660)&(b.minute<end)&(b.vremya==b.vremya.dt.floor('10min'))
    factor = (2 if strategy=='S5' else 3)+offset*.5
    rows = []
    common = ctx['days'].reindex(b.den[use])
    for row,day in zip(b[use].itertuples(),common.itertuples()):
        for direction in (1,-1):
            if not (up if direction>0 else down).iat[row.Index]:
                continue
            level = float((upper if direction==1 else lower)[row.Index])
            ready = bool(row.source_ready and day.A20>0 and day.Q0>0)
            threshold = factor*row.Vbar20
            if np.isinf(threshold) or not np.isfinite([row.typical,level]).all():
                raise ValueError('Invalid C118 inputs')
            ok = bool(np.isfinite(threshold) and row.volume>0 and row.volume>=threshold)
            rows.append((ctx['ticker'],row.bar,direction,level,row.typical,float(row.volume),ready,ok,ready and ok))
    return pd.DataFrame(rows,columns=CROSSES)


def statistic(points,close,hypothesis):
    weights = [Fraction.from_float(float(r.weight)) for r in points]
    follow = [r.typical for r in points[1:]]+[close]
    def sign(a,b):
        return 1 if a>b else (-1 if a<b else 0)
    a = sum(w*r.direction for w,r in zip(weights,points))
    b = sum(w*sign(close,r.level) for w,r in zip(weights,points))
    f = sum(w*sign(z,r.typical) for w,z,r in zip(weights,follow,points))
    data = dict(bars=[r.bar for r in points],z=[float(x).hex() for x in follow],
                A=str(a),B=str(b),F=str(f))
    return json.dumps(data,sort_keys=True,separators=(',',':')),(a,b,f)[hypothesis-1]>0


def evaluate(contexts,name,offset,damage):
    strategy = name[5:7]
    streams,summaries,accepted = [],[],[]
    for ticker,ctx in contexts.items():
        frame = crossings(ctx,strategy,offset)
        streams.append(frame)
        slots,groups = {},{}
        raw = ctx['bars']
        for r in frame.itertuples():
            if r.qualified:
                groups.setdefault(raw.den.iat[r.bar],[]).append(r)
        std = ctx['standard']
        for row in std.loc[std.vremya==std.den+END].itertuples():
            slots[row.den] = row
        for day in ctx['source_days'].index:
            at = day+END+STEP
            if damage and (at>damage[0] or (at==damage[0] and not damage[1])):
                continue
            row = slots.get(day)
            stats,ok = '',False
            if row is None:
                reason = 'missing'
            elif row.volume==0:
                reason = 'zero'
            elif day not in groups:
                reason = 'none'
            else:
                stats,ok = statistic(groups[day],row.close,int(name[-1]))
                reason = 'accepted' if ok else 'rejected'
            summaries.append((ticker,day,-1 if row is None else row.bar,reason,stats,ok))
            if ok:
                sid = f'C118|{strategy}|{ticker}|{at.isoformat()}|{name}|{offset}'
                accepted.append((ticker,sid,strategy,row.bar,row.vremya,at,day,True,
                                 ctx['days'].loc[day,'Q0'],groups[day][-1].level,'ready'))
    return dict(crossings=pd.concat([x for x in streams if len(x)] or streams[:1],ignore_index=True),
        evening=pd.DataFrame(summaries,columns=EVENING),events=pd.DataFrame(accepted,columns=EVENTS))
