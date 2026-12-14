"""Own exact causal observations and canonical scientific evidence."""
from fractions import Fraction
import json
import pandas as pd

DECISIONS='ticker decision_time route selected reason'.split()
ORDERS='ticker decision_time route status bar'.split()
LEDGER='ticker decision_time route bar timestamp x fee price reason'.split()
PROBES='ticker timestamp kind reason witness'.split()


def ratio(a,b):return Fraction(float(a))/Fraction(float(b))


def median(values):
    z=sorted(values);n=len(z)
    return z[n//2] if n%2 else (z[n//2-1]+z[n//2])/2


def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)


def probe(rows,t,time,kind,reason,witness):
    rows.append(dict(ticker=t,timestamp=time,kind=kind,reason=reason,witness=canonical(witness)))


def quote(cache,t,time,standard=True):
    frame=cache.contexts[t]['standard' if standard else 'bars'];start=time-pd.Timedelta(minutes=10)
    times=cache.times[t,standard];i=int(times.searchsorted(start))
    if i>=len(times) or times[i]!=start or time.normalize()!=start.normalize():return None
    if float(frame.volume.iloc[i])<=0:return None
    return float(frame.close.iloc[i])


def growth(cache,t,s,time,standard=True):
    a=quote(cache,t,s,standard);b=quote(cache,t,time,standard)
    return None if a is None or b is None else ratio(b,a)


def group(cache,t,s,time,standard=True):
    values={j:growth(cache,j,s,time,standard) for j in sorted(cache.raw) if j!=t}
    return {j:v for j,v in values.items() if v is not None}


def protection(cache,t,active,time,policy,probes):
    f=active['F'];own=None;g={};reason='late'
    if f<time:
        q=quote(cache,t,time,False);reason='missing'
        if q is not None:
            own=ratio(q,active['price']);reason='peers'
            if f+pd.Timedelta(minutes=10)<=time:
                for j in sorted(cache.raw):
                    if j==t:continue
                    b=cache.contexts[j]['bars'];times=cache.times[j,False];i=int(times.searchsorted(f))
                    qj=quote(cache,j,time,False)
                    if i<len(b) and times[i]==f and b.volume.iloc[i]>0 and qj is not None:g[j]=ratio(qj,b.open.iloc[i])
            if len(g)>=8:reason='sell' if policy=='UNCOND' or (own<1 and own<median(g.values())) else 'keep'
    probe(probes,t,time,'protection',reason,dict(own=None if own is None else str(own),g={j:str(v) for j,v in g.items()}))
    return reason=='sell'
