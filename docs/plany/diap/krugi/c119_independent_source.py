"""Independent scheduled admissions and strict daily evidence, no author selectors."""
import json
import pandas as pd
from c114_independent_source import ready_levels,EVENT
from c119_independent_events import recovery,ranks,excursions
EVENING='ticker day end_bar reason stats admitted'.split()


def slot(raw,day,minute):
    times=pd.DatetimeIndex(raw.vremya);stamp=day+pd.Timedelta(minutes=minute);i=int(times.searchsorted(stamp))
    return i if i<len(raw) and times[i]==stamp else -1


def observation(contexts,ticker,day,strategy,mechanism,offset,readiness,rankcache):
    ctx=contexts[ticker];raw=ctx['bars'];base,end=(slot(raw,day,m) for m in (650,1060))
    ready,levels,guards=readiness[ticker]
    if min(base,end)<0:return end,'missing',None,False
    if raw.volume.iloc[base]<=0 or raw.volume.iloc[end]<=0:return end,'zero',None,False
    if not(ready[base] and ready[end]):return end,'cold',None,False
    reason='rejected';hit=False
    if mechanism==1:stats,hit=recovery(raw,day,(2,3,4)[offset+1])
    elif mechanism==2:
        mid=slot(raw,day,770)
        if mid<0 or raw.volume.iloc[mid]<=0:return end,'incomplete',None,False
        stats,hit,n=ranks(contexts,ticker,day,mid,offset,rankcache)
        if n<8:return end,'support',stats,False
    else:
        stats,hit,broken=excursions(raw,day,levels[base],offset)
        if broken:return end,'broken',stats,False
    if hit:
        guard=bool(guards[end] and (mechanism!=3 or raw.close.iloc[end]>=levels[base]))
        reason='accepted' if guard else 'guard'
    return end,reason,stats,bool(reason=='accepted')


def generate(contexts,name,offset,error=None):
    strategy=name[5:7];mechanism=int(name[-1]);rows=[];events=[];rankcache={}
    readiness={t:ready_levels(ctx,strategy) for t,ctx in contexts.items()}
    for ticker,ctx in sorted(contexts.items()):
        for date in sorted(ctx['standard'].den.unique()):
            day=pd.Timestamp(date);start=day+pd.Timedelta(minutes=1060);at=start+pd.Timedelta(minutes=10)
            if error is not None and (at>error[0] if error[1] else at>=error[0]):continue
            end,reason,stats,admitted=observation(contexts,ticker,day,strategy,mechanism,offset,readiness,rankcache)
            rows.append(dict(ticker=ticker,day=day,end_bar=end,reason=reason,
                stats='' if stats is None else json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False),admitted=admitted))
            if admitted:
                events.append(dict(ticker=ticker,source_id=f'C119|{strategy}|{ticker}|{at.isoformat()}|{name}|{offset}',strategy=strategy,
                    bar=end,signal_start=start,signal_time=at,signal_date=day,admission_ready=True,
                    Q0=float(ctx['days'].loc[day,'Q0']),L_star=float(readiness[ticker][1][end]),reason='ready'))
    return dict(evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENT))
