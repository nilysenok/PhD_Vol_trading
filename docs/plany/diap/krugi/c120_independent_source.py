"""Own fixed-time C120 observer, validated closed-prefix contexts and evidence."""
import json
import pandas as pd
from c114_independent_source import ready_levels,EVENT
from c119_independent_source import slot
from c120_independent_events import above,after_negative,rising
EVENING='ticker day end_bar reason stats admitted'.split()


def observation(ctx,day,mechanism,offset,readiness):
    raw=ctx['bars'];base,end=(slot(raw,day,m) for m in (650,1060));ready,levels,guards=readiness
    if min(base,end)<0:return end,'missing',None,False
    if raw.volume.iloc[base]<=0 or raw.volume.iloc[end]<=0:return end,'zero',None,False
    if not(ready[base] and ready[end]):return end,'cold',None,False
    if mechanism==1:
        for minute in (1040,1050):
            at=slot(raw,day,minute)
            if at<0 or raw.volume.iloc[at]<=0:return end,'incomplete',None,False
    times=pd.DatetimeIndex(raw.vremya);lo=times.searchsorted(day+pd.Timedelta(minutes=650));hi=times.searchsorted(day+pd.Timedelta(minutes=1070))
    rows=[r for r in raw.iloc[lo:hi].itertuples() if r.vremya.value%600000000000==0 and r.volume>0]
    stats,hit,why=(above,after_negative,rising)[mechanism-1](rows,offset,raw.iloc[end])
    reason=why or ('rejected' if not hit else 'accepted' if guards[end] else 'guard')
    return end,reason,stats,bool(reason=='accepted')


def generate(contexts,name,offset,error=None):
    strategy=name[5:7];mechanism=int(name[-1]);rows=[];events=[]
    readiness={t:ready_levels(ctx,strategy) for t,ctx in contexts.items()}
    for ticker,ctx in sorted(contexts.items()):
        for date in sorted(ctx['standard'].den.unique()):
            day=pd.Timestamp(date);start=day+pd.Timedelta(minutes=1060);at=start+pd.Timedelta(minutes=10)
            if error is not None and (at>error[0] if error[1] else at>=error[0]):continue
            end,reason,stats,admitted=observation(ctx,day,mechanism,offset,readiness[ticker])
            rows.append(dict(ticker=ticker,day=day,end_bar=end,reason=reason,
                stats='' if stats is None else json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False),admitted=admitted))
            if admitted:
                events.append(dict(ticker=ticker,source_id=f'C120|{strategy}|{ticker}|{at.isoformat()}|{name}|{offset}',strategy=strategy,
                    bar=end,signal_start=start,signal_time=at,signal_date=day,admission_ready=True,
                    Q0=float(ctx['days'].loc[day,'Q0']),L_star=float(readiness[ticker][1][end]),reason='ready'))
    return dict(evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENT))
