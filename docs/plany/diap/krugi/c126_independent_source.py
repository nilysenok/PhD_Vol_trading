"""Own base priority, exact zero provenance and one nonrecursive quartet opportunity."""
import json
from fractions import Fraction
import pandas as pd
from c118_independent_source import EVENING,EVENT
from c126_independent_data import state,quote
from c126_independent_math import evaluate


def observation(prepared,sums,t,i,strategy,kind,mode,offset):
    data=prepared[t];d=data['dates'][i];a=data['cols'];end=int(data['slots'][d][1]);now=state(sums,t,d)
    if end<0:return 'missing',{},None,-1
    bar=int(a['bar'][end])
    if a['volume'][end]<=0:return 'zero',{},None,bar
    stats=dict(A=str(now['A']),n=now['n'])
    if now['A']>0:return 'base',stats,Fraction(now['last']),bar
    if now['A']<0:return 'sell',stats,None,bar
    if i<3 or data['dates'][i-3]<pd.Timestamp('2015-01-01'):return 'history',stats,None,bar
    quad=data['dates'][i-3:i+1]
    if any((b-a).days>4 for a,b in zip(quad,quad[1:])):return 'calendar',stats,None,bar
    if any(quote(data,day,strategy) is None for day in quad) or quote(data,quad[-2],strategy,offset) is None:return 'unready',stats,None,bar
    reason,anchor=evaluate(prepared,sums,t,quad,strategy,kind,mode,offset,stats)
    return reason,stats,anchor,bar


def generate(prepared,sums,crossings,name,strategy,kind,mode,offset,error):
    rows=[];events=[]
    for t,data in sorted(prepared.items()):
        for i,d in enumerate(data['dates']):
            at=d+pd.Timedelta(minutes=1070)
            if error is not None and (at>error[0] if error[1] else at>=error[0]):continue
            reason,stats,anchor,bar=observation(prepared,sums,t,i,strategy,kind,mode,offset)
            yes=reason in ('base','extra');text='' if not stats else json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
            rows.append(dict(ticker=t,day=d,end_bar=bar,reason=reason,stats=text,admitted=bool(yes)))
            if yes:
                q=float(data['cols']['Q0'][data['slots'][d][1]])
                events.append(dict(ticker=t,source_id=f'C126|{strategy}|{t}|{at.isoformat()}|{name}|{offset}',strategy=strategy,
                    bar=bar,signal_start=at-pd.Timedelta(minutes=10),signal_time=at,signal_date=d,
                    admission_ready=True,Q0=q,L_star=float(anchor),reason='ready'))
    return dict(crossings=crossings.copy(deep=True),evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENT))
