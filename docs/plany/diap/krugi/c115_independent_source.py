"""Own C110 native stream followed by exact fixed-time evening admissions."""
import pandas as pd
from c112_independent_source import generate as native
from c112_independent_schema import frame
from c115_independent_math import statistics,admitted,canonical

EVENING=['ticker','source_id','bar','end_bar','reason','stats','admitted']
EVENT=['ticker','source_id','strategy','bar','signal_start','signal_time','signal_date','admission_ready','Q0','L_star','reason']


def source_tables(contexts,strategy):
    records=[]
    for ticker,ctx in contexts.items():records.extend(native(ctx,strategy)['events'].to_dict('records'))
    return frame('events',records)


def observation(ctx,event,error=None):
    raw=ctx['bars'];start=pd.Timestamp(event['signal_date'])+pd.Timedelta(hours=17,minutes=40)
    at=start+pd.Timedelta(minutes=10)
    if error is not None and (at>error[0] if error[1] else at>=error[0]):return None
    if not event['admission_ready']:return -1,event['reason'],None
    times=pd.DatetimeIndex(raw.vremya);end=int(times.searchsorted(start))
    if end==len(raw) or times[end]!=start:return -1,'missing',None
    if raw.volume.iloc[end]==0:return end,'zero',None
    selected=[i for i in range(int(event['bar']),end+1) if times[i].normalize()==start.normalize()
        and times[i].weekday()<5 and 600<=times[i].hour*60+times[i].minute<1140 and raw.volume.iloc[i]>0]
    if len(selected)<2:return end,'short',None
    return end,'ready',statistics(raw,selected,float(event['L_star']),float(raw.close.iloc[end]))


def evening(contexts,sources,name,q,error=None,cache=None):
    strategy=name[5:7];mechanism=int(name[-1]);rows=[];events=[]
    cache={} if cache is None else cache
    for event in sources.to_dict('records'):
        ticker=event['ticker'];ctx=contexts[ticker];key=event['source_id']
        if key not in cache:cache[key]=observation(ctx,event,error)
        state=cache[key]
        if state is None:continue
        end,reason,stats=state
        decision=False
        if stats is not None:
            close=float(ctx['bars'].close.iloc[end])
            decision=admitted(stats,close,float(event['L_star']),mechanism,q)
            reason='accepted' if decision else 'rejected'
        rows.append(dict(ticker=ticker,source_id=key,bar=int(event['bar']),end_bar=end,
            reason=reason,stats='' if stats is None else canonical(stats),admitted=bool(decision)))
        if decision:
            start=pd.Timestamp(ctx['bars'].vremya.iloc[end]);at=start+pd.Timedelta(minutes=10)
            events.append(dict(ticker=ticker,source_id=f'C115|{strategy}|{ticker}|{at.isoformat()}|{name}|{q[0]}/{q[1]}',
                strategy=strategy,bar=end,signal_start=start,signal_time=at,signal_date=start.normalize(),
                admission_ready=True,Q0=event['Q0'],L_star=event['L_star'],reason='ready'))
    return dict(sources=sources.copy(deep=True),evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENT))
