"""Own first eligible close. Completed historical hours use an exact six-start test."""
from bisect import bisect_left
import math
import pandas as pd
from c114_independent_source import ready_levels, require, EVENT

STEP = pd.Timedelta(minutes=10)
HOUR = pd.Timedelta(hours=1)
HOURS = 'ticker at bar d1 d2 d3 d4 m_mask b_mask ready discount anchor reason'.split()
SLOTS = [(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1),(2,0),(3,0)]
PAIR = {'C131:T-S6':(1,4),'C131:DAY-S6':(1,4),'C131:LEFT-S6':(0,3),
        'C131:RIGHT-S6':(2,5),'C131:OLD-S6':(6,7)}


def permit(name,mask):
    if name=='C131:BASE-S6':
        return True
    return all((mask>>bit)&1 for bit in PAIR[name])


def complete(std):
    # With non-overlap established, six aligned M10 starts exhaust the hour.
    signs = {}
    ns = pd.DatetimeIndex(std.vremya).as_unit('ns').asi8
    for j in range(5,len(ns)):
        if ns[j-5]%HOUR.value or ns[j]-ns[j-5]!=5*STEP.value:
            continue
        if (std.volume.iloc[j-5:j+1]>0).all():
            start = pd.Timestamp(ns[j-5])
            signs[start.normalize(),start.hour] = int(std.close.iat[j]>std.open.iat[j-5])
    return signs


def masks(signs,prior,hour):
    m = b = 0
    for bit,(index,shift) in enumerate(SLOTS):
        sign = signs.get((prior[index],hour+shift))
        if sign is not None:
            m |= 1<<bit
            b |= sign<<bit
    return m,b


def qualify(row):
    if row is None:
        return 'missing'
    if row.volume==0:
        return 'zero'
    if row.native_history<21:
        return 'cold'
    values = (row.A14,row.Vbar20,row.A20,row.Q0)
    require(all(math.isfinite(x) for x in (*values,row.Wstd,row.R3)),'Defined level')
    return 'ready' if min(values)>0 else 'nonpositive'


def generate(contexts,first,horizon):
    reached = []
    events = []
    schedule = {}
    if first<=horizon:
        for day in pd.bdate_range(first.normalize(),horizon.normalize()):
            schedule[day] = [at for h in range(11,17) if first<=(at:=day+h*HOUR)<=horizon]
    for ticker,ctx in sorted(contexts.items()):
        ready_levels(ctx,'S6')
        std = ctx['standard']
        starts = {s.decision_time:s for s in std.itertuples()
                  if s.decision_time.value%HOUR.value==0 and 11<=s.decision_time.hour<=16}
        signs = complete(std)
        dates = list(pd.DatetimeIndex(std.den.unique()))
        for day,times in schedule.items():
            n = bisect_left(dates,day)
            prior = dates[max(0,n-4):n][::-1]
            prior.extend([pd.NaT]*(4-len(prior)))
            for at in times:
                row = starts.get(at)
                m,b = masks(signs,prior,at.hour)
                reason = qualify(row)
                ready = reason=='ready'
                if ready:
                    level = float(row.Wstd)-.6*float(row.A14)
                    require(math.isfinite(level),'Bad discount')
                discount = ready and row.close<=level
                anchor = discount and m==255
                bar = int(row.bar) if row is not None else -1
                reached.append((ticker,at,bar,*prior,m,b,ready,discount,anchor,reason))
                if anchor:
                    key = f'C131|S6|{ticker}|{at.isoformat()}|DAY'
                    events.append((ticker,key,'S6',bar,at-STEP,at,day,True,float(row.Q0),level,'day'))
                    break
    return pd.DataFrame(reached,columns=HOURS),pd.DataFrame(events,columns=EVENT)
