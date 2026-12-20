"""Role 2. Consume closes, decisions and opens in that order. Never look up a future sale."""
from fractions import Fraction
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


def test_close(row,i,trade):
    rule=trade["event"]
    if not rule.threshold or trade["index"]!=-1:
        return
    offset=row.vremya-rule.signal_date
    if offset<85*STEP or offset>102*STEP or offset.value%STEP.value:
        return
    ratio=Fraction(rule.threshold)
    n,m=float(row.close).as_integer_ratio()
    under=n*ratio.denominator<ratio.numerator*m
    if under==(rule.reason=="C"):
        trade.update(index=i,trigger=row.vremya+STEP,due=row.vremya+STEP+STEP)


def simulate(raw,events,ticker,horizon):
    x=np.zeros(len(raw))
    decisions,orders,ledger,campaigns=[],[],[],[]
    limit=raw.vremya.iat[-1]+STEP
    holding=pending=spent=sale=None
    # Opportunities always correspond to an own exact close. Visiting that close
    # before the next raw opening also covers gaps between successive bars.
    rows=iter(events.itertuples())
    event=next(rows,None)
    for i,row in enumerate(raw[["vremya","open","close","zapret_div"]].itertuples(index=False)):
        now=row.vremya
        if pending and now>=order[6]:
            order[3]=order[7]="expired"
            pending=None
        if holding and now>=holding["due"]:
            campaigns.append(record(ticker,holding,i,now,limit))
            ledger.append((ticker,i,now,1.,0.,-1.,.0005,float(row.open),holding["event"].source_id,
                          "cap" if holding["index"]<0 else "early",holding["due"]))
            holding=None
            sale=now.normalize()
        if pending and now>=order[5]:
            order[4]=i
            order[3]=order[7]="div" if row.zapret_div else "filled"
            if not row.zapret_div:
                if holding:
                    raise ValueError("two concurrent orders")
                d=pending.signal_date
                sixth=weekday(d,6)+pd.Timedelta(hours=10)
                normal=weekday(d,1)+pd.Timedelta(hours=10,minutes=10) if pending.session=="NIGHT" else (
                        d+pd.Timedelta(hours=17,minutes=30))
                holding=dict(event=pending,when=now,entry=i,normal=min(sixth,normal),six=sixth,
                             due=min(sixth,normal),trigger=pd.NaT,index=-1)
                ledger.append((ticker,i,now,0.,1.,1.,.0005,float(row.open),pending.source_id,"entry",normal))
            pending=None
        if holding:
            x[i]=1.
            test_close(row,i,holding)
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
        campaigns.append(record(ticker,holding,-1,pd.NaT,limit))
    if pending:
        if limit>=order[6]:
            order[3]="expired"
        if horizon>=order[6]:
            order[7]="expired"
    return x,(decisions,list(map(tuple,orders)),ledger,campaigns)
