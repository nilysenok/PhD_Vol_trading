"""Role 2. Consume closes, decisions and opens in that order. Never look up a future sale."""
import numpy as np
import pandas as pd

STEP=pd.Timedelta(minutes=10)
DAY=pd.Timedelta(days=1)


def weekday(date,n):
    while n:
        date+=DAY
        n-=int(date.weekday()<5)
    return date


def record(ticker,trade,exit_index,exit_time,limit):
    at=trade["when"]
    t=at.normalize()
    last=exit_time if exit_index>=0 else limit
    elapsed=0
    while t+DAY<=last:
        t+=DAY
        elapsed+=int(t.weekday()<=4)
    edge=trade["six"]
    return (ticker,trade["event"].source_id,trade["event"].session,trade["entry"],at,
            trade["normal"],trade["index"],trade["trigger"],trade["due"],exit_index,exit_time,
            edge,elapsed,elapsed>6,last>edge,limit)


def simulate(raw,events,ticker,horizon,clock=None):
    x=np.zeros(len(raw))
    decisions,orders,ledger,campaigns=[],[],[],[]
    limit=raw.vremya.iat[-1]+STEP
    holding=pending=spent=sale=None
    # Opportunities always correspond to an own exact close. Visiting that close
    # before the next raw opening also covers gaps between successive bars.
    rows=iter(events.itertuples())
    event=next(rows,None)
    if clock is None:
        moves=enumerate(raw[["vremya","open","zapret_div"]].itertuples(index=False))
    else:
        moves=zip(clock.kept,clock.raw.itertuples(index=False))
    for i,row in moves:
        now=row.vremya
        if pending and now>=order[6]:
            order[3]=order[7]="expired"
            pending=None
        if holding and now>=holding["due"]:
            x[holding["entry"]:i]=1.
            campaigns.append(record(ticker,holding,i,now,limit))
            ledger.append((ticker,i,now,1.,0.,-1.,.0005,float(row.open),holding["event"].source_id,
                          "cap" if holding["index"]<0 else "early",holding["due"]))
            holding=None
            sale=now.normalize()
        if pending and now>=order[5] and (pending.session=="NIGHT" or now==order[5]):
            order[4]=i
            order[3]=order[7]="div" if row.zapret_div else "filled"
            if not row.zapret_div:
                if holding:
                    raise ValueError("two concurrent orders")
                d=pending.signal_date
                sixth=weekday(d,6)+pd.Timedelta(hours=10)
                normal=weekday(d,1)+pd.Timedelta(hours=10,minutes=10) if pending.session=="NIGHT" else (
                        d+pd.Timedelta(hours=17,minutes=20))
                holding=dict(event=pending,when=now,entry=i,normal=min(sixth,normal),six=sixth,
                             due=min(sixth,normal),trigger=pd.NaT,index=-1)
                ledger.append((ticker,i,now,0.,1.,1.,.0005,float(row.open),pending.source_id,"entry",normal))
            pending=None
        if event is None or event.bar!=i:
            continue
        t=now+STEP
        d=event.signal_date
        if t!=event.signal_time or pending is not None:
            raise ValueError("decision clock")
        checks=(holding is not None and holding["event"].session=="DAY",sale==d,spent==d,
                holding is not None and holding["event"].session=="NIGHT")
        labels=("holding_day","sold","submitted","holding_night")
        label=next((k for flag,k in zip(checks,labels) if flag),"selected")
        decisions.append((ticker,event.source_id,i,t,event.session,not any(checks),label,*checks))
        if not any(checks):
            spent=d
            pending=event
            if event.session=="DAY":
                first,stop=t+STEP,t+2*STEP
            else:
                first,stop=t+3*STEP,t+7*STEP
            order=[ticker,event.source_id,i,"pending",-1,first,stop,"pending"]
            orders.append(order)
        event=next(rows,None)
    if event is not None:
        raise ValueError("unobserved event")
    if holding:
        x[holding["entry"]:]=1.
        campaigns.append(record(ticker,holding,-1,pd.NaT,limit))
    if pending:
        if limit>=order[6]:
            order[3]="expired"
        if horizon>=order[6]:
            order[7]="expired"
    return x,(decisions,list(map(tuple,orders)),ledger,campaigns)


class OpeningIndex:
    """Only candidate decision bars, possible entries and first available exits."""
    def __init__(self,frame):
        t=pd.DatetimeIndex(frame.vremya)
        if not len(t) or t.hasnans or not t.is_unique or not t.is_monotonic_increasing or t.tz:
            raise ValueError("clock")
        day=t.normalize()
        elapsed=t-day
        idx=np.flatnonzero((elapsed==68*STEP)|(elapsed==106*STEP)|(elapsed==70*STEP))
        nights=np.flatnonzero((elapsed>=110*STEP)&(elapsed<114*STEP))
        first=nights[~day[nights].duplicated()]
        due=day[elapsed==70*STEP]+104*STEP
        next_day=[weekday(d,1)+61*STEP for d in day[first]]
        sell=t.searchsorted(due.append(pd.DatetimeIndex(next_day)))
        self.kept=np.unique(np.r_[idx,first,sell[sell<len(t)]]).tolist()
        self.raw=frame[["vremya","open","zapret_div"]].iloc[self.kept].reset_index(drop=True)
