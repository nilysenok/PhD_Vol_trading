"""Role 1. Visit ordered opportunities and find the next own raw opening by index."""
from fractions import Fraction
import numpy as np
import pandas as pd
from units01 import require

STEP=pd.Timedelta(minutes=10)


def exit_time(raw,when,event,entry,expiry):
    if not event.threshold:
        return -1,expiry
    level=Fraction(event.threshold)
    origin=event.signal_date+pd.Timedelta(hours=10)
    for i in range(entry,len(when)):
        if when[i]>origin+42*STEP:
            break
        if (when[i]-origin)%STEP!=pd.Timedelta(0):
            continue
        value=Fraction(float(raw.close.iat[i]))
        if (value<level if event.reason=="C" else value>=level):
            return i,when[i]+2*STEP
    return -1,expiry


def simulate(raw,events,ticker,horizon):
    times=pd.DatetimeIndex(raw.vremya)
    own=times[-1]+STEP
    x=np.zeros(len(times))
    decisions,orders,ledger,campaigns=[],[],[],[]
    last=None
    spent=None
    for e in events.itertuples():
        d,s=e.signal_date,e.source_id
        day=e.session=="DAY"
        occupied=last is not None and (last[0]==len(times) or times[last[0]]>=e.signal_time)
        sold=last is not None and not occupied and times[last[0]].normalize()==d
        submitted=spent==d
        live_day=occupied and last[1]=="DAY"
        prior=occupied and not live_day
        reason="holding_day" if live_day else "sold" if sold else "submitted" if submitted else (
               "holding_night" if prior else "selected")
        decisions.append((ticker,s,e.bar,e.signal_time,e.session,reason=="selected",reason,
                          live_day,sold,submitted,prior))
        if reason!="selected":
            continue
        spent=d
        start=d+pd.Timedelta(minutes=850 if day else 1100)
        end=d+pd.Timedelta(minutes=860 if day else 1140)
        i=int(times.searchsorted(start))
        if i==len(times) or times[i]>=end:
            orders.append((ticker,s,e.bar,"expired" if own>=end else "pending",-1,start,end,
                           "expired" if horizon>=end else "pending"))
            continue
        status="div" if raw.zapret_div.iat[i] else "filled"
        orders.append((ticker,s,e.bar,status,i,start,end,status))
        if status=="div":
            continue
        require(not occupied and not x[i],"overlap")
        normal=d+105*STEP if day else d+pd.offsets.BDay(1)+61*STEP
        sixth=d+pd.offsets.BDay(6)+60*STEP
        cap=min(normal,sixth)
        signal,due=exit_time(raw,times,e,i,cap)
        j=int(times.searchsorted(due))
        last=j,e.session
        x[i:j]=1.
        sold_at=times[j] if j<len(times) else pd.NaT
        asof=sold_at if pd.notna(sold_at) else own
        days=int(np.busday_count(d.date()+pd.Timedelta(days=1),asof.date()+pd.Timedelta(days=1)))
        campaigns.append((ticker,s,e.session,i,times[i],cap,signal,times[signal]+STEP if signal>=0 else pd.NaT,
                          due,j if j<len(times) else -1,sold_at,sixth,days,days>6,asof>sixth,own))
        ledger.append((ticker,i,times[i],0.,1.,1.,.0005,float(raw.open.iat[i]),s,"entry",cap))
        if j<len(times):
            ledger.append((ticker,j,sold_at,1.,0.,-1.,.0005,float(raw.open.iat[j]),s,
                           "early" if signal>=0 else "cap",due))
    return x,(decisions,orders,ledger,campaigns)
