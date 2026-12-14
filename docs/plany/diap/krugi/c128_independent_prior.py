"""Scalar canonical completed-day REF features, separate from financial aggregation."""
import math,hashlib,itertools,json
import pandas as pd
from c114_independent_source import require
PRIOR=['ticker','den','value']
AUDIT=['ticker','bar','kind','detail']


def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def prior(market,tables):
    out=[];days={(r.ticker,pd.Timestamp(r.den)):float(r.net) for r in tables['dni'].itertuples()}
    for t,b in sorted(market['bary'].items()):
        x=tables['positions'].loc[tables['positions'].ticker==t,'position'].to_numpy(float)
        terms={};held={};previous=0.;last=None
        for i,r in enumerate(b.itertuples()):
            day=pd.Timestamp(r.vremya).normalize();o=float(r.open);c=float(r.close);div=float(getattr(r,'div',0.))
            if day not in terms:terms[day]=[];held[day]=bool(previous)
            term=((previous*math.log(o/(o if last is None else last))+(previous*.87)*div)+float(x[i])*math.log(c/o))-.0005*abs(float(x[i])-previous)
            terms[day].append(term);previous=float(x[i]);last=c
        for day,values in terms.items():
            net=math.fsum(values);require(abs(net-days[t,day])<=2e-12,'REF canonical daily mismatch')
            if held[day] and day.year>=2015:out.append(dict(ticker=t,den=day,value=str(round(float(net)*1e12))))
    return pd.DataFrame(out,columns=PRIOR)


def pair_index(frame):
    maps={t:dict(zip(f.den.map(pd.Timestamp),f.value.map(int))) for t,f in frame.groupby('ticker',sort=True)};out={}
    for a,b in itertools.combinations(sorted(maps),2):
        dates=sorted(maps[a].keys()&maps[b].keys());out[a,b]=[(d,maps[a][d],maps[b][d]) for d in dates]
    return out


def conflicts(available,day,history,mode):
    losers=set();records=[]
    for a,b in itertools.combinations(sorted(available),2):
        candidates=history.get((a,b),[]);left,right,date=0,0,''
        import bisect
        i=bisect.bisect_left(candidates,(day,))-1
        if i>=0:d,left,right=candidates[i];date=d.strftime('%Y-%m-%d')
        winner=''
        if date and left<0 and right<0 and left!=right:
            if mode=='NEUTRAL':winner=min((a,b),key=lambda t:(hashlib.sha256((day.strftime('%Y-%m-%d')+'|'+t).encode()).hexdigest(),t))
            else:winner=a if (left>right)==(mode!='REVERSE') else b
            losers.add(b if winner==a else a)
        records.append(dict(ticker=a,bar=int(available[a]['bar']),kind='pair',detail=encoded(dict(other=b,day=date,left=left,right=right,winner=winner))))
    return losers,records
