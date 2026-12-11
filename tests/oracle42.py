"""Independent draft42 oracles, standard library only; not executed here."""
from datetime import timedelta
import math


def weekly(days,opens,highs,lows,closes):
    if not(len(days)==len(opens)==len(highs)==len(lows)==len(closes)):
        raise ValueError('same daily vectors required')
    out={};previous=None
    for d,o,h,l,c in zip(days,opens,highs,lows,closes):
        if previous is not None and d<=previous:raise ValueError('ordered unique daily dates required')
        if not all(math.isfinite(x) and x>0 for x in (o,h,l,c)) or not l<=min(o,c)<=max(o,c)<=h:
            raise ValueError('invalid daily OHLC')
        previous=d;sunday=d+timedelta(days=6-d.weekday())
        if sunday not in out:out[sunday]=[o,h,l,c]
        else:
            out[sunday][1]=max(out[sunday][1],h)
            out[sunday][2]=min(out[sunday][2],l)
            out[sunday][3]=c
    return out,min(out) if out else None


def weekly_allowed(aggregates,first_week,signal_day,window,threshold):
    last=signal_day-timedelta(days=signal_day.weekday()+1)
    labels=[last-timedelta(days=7*k) for k in range(window,-1,-1)]
    if any(d==first_week or d not in aggregates for d in labels):return False,'history'
    count=sum(aggregates[b][1]>aggregates[a][1] and aggregates[b][2]>aggregates[a][2]
              for a,b in zip(labels,labels[1:]))
    return 100*count>=threshold*window,'known'


def phase_counts(base,bar_days,daily_days):
    counts={d:0 for d in daily_days}
    for i,on in enumerate(base):
        if bar_days[i] not in counts:raise ValueError('bar outside daily session history')
        if on and (i==0 or not base[i-1]):counts[bar_days[i]]+=1
    return counts


def churn_allowed(counts,daily_days,signal_day,window,maximum):
    prior=[d for d in daily_days if d<signal_day]
    if len(prior)<window:return False,'history'
    return sum(counts[d] for d in prior[-window:])<=maximum,'known'


def retest(base,multipliers,closes,sessions,timeout,pct):
    if not(len(base)==len(multipliers)==len(closes)==len(sessions)):raise ValueError('same bar vectors required')
    if any(not math.isfinite(c) or c<=0 for c in closes):raise ValueError('invalid close')
    result=[];accepted=refused=dip=False;level=None;origin=None
    for i,on in enumerate(base):
        if not on:
            accepted=refused=dip=False;result.append(False);continue
        if i==0 or not base[i-1]:
            level=closes[i];origin=sessions[i];accepted=refused=dip=False
            result.append(False);continue
        if not accepted and sessions[i]-origin>timeout:refused=True
        if not accepted and not refused:
            had_dip=dip
            if closes[i]<=level*(1-pct/100):dip=True
            if had_dip and closes[i]>=level:accepted=True
        result.append(bool(accepted))
    return result,list(multipliers)
