"""Own delayed order state machine, closes before simultaneous opens."""
import numpy as np
import pandas as pd
from c110_independent_clock import next_weekday
from c114_independent_pipeline import DECISIONS,LEDGER

ORDERS=['ticker','source_id','bar','status','open_bar']


def fill(row,pending,ticker,ledger):
    event,order=pending
    order.update(status='div' if bool(row.zapret_div) else 'filled',open_bar=int(row.bar))
    if order['status']=='div':return None
    cap=next_weekday(row.den,minute=630 if event['strategy']=='S5' else 610)
    ledger.append(dict(ticker=ticker,bar=int(row.bar),timestamp=row.vremya,old_x=0.,x=1.,delta_x=1.,
        fee=.0005,price=float(row.open),source_id=event['source_id'],reason='entry',cap=cap))
    return dict(source_id=event['source_id'],cap=cap)


def simulate(raw,events,ticker,horizon):
    b=raw.copy().reset_index(drop=True);b['bar']=np.arange(len(b));b['den']=b.vremya.dt.normalize()
    opens={r.vremya:r for r in b.itertuples()};closes={r.signal_time:r._asdict() for r in events.itertuples(index=False)}
    position=np.zeros(len(b));decisions=[];orders=[];ledger=[];active=None;pending=None;blocked=None
    for time in sorted(set(opens)|set(closes)):
        day=time.normalize()
        if pending is not None and time>=pd.Timestamp(pending[0]['signal_date'])+pd.Timedelta(hours=19):
            pending[1]['status']='expired';pending=None
        event=closes.get(time)
        if event is not None:
            selected=bool(day.year>=2015 and active is None and blocked!=day)
            reason='warmup' if day.year<2015 else 'selected' if selected else 'occupied_or_closed_day'
            decisions.append(dict(ticker=ticker,source_id=event['source_id'],bar=int(event['bar']),
                decision_time=time,action='source',selected=selected,reason=reason))
            if selected:
                order=dict(ticker=ticker,source_id=event['source_id'],bar=int(event['bar']),status='pending',open_bar=-1)
                orders.append(order);pending=(event,order)
        row=opens.get(time)
        if row is None:continue
        if active is not None and time>=active['cap']:
            ledger.append(dict(ticker=ticker,bar=int(row.bar),timestamp=time,old_x=1.,x=0.,delta_x=-1.,
                fee=.0005,price=float(row.open),source_id=active['source_id'],reason='cap',cap=active['cap']))
            active=None;blocked=day
        if pending is not None and day==pd.Timestamp(pending[0]['signal_date']) and 1100<=time.hour*60+time.minute<1140:
            active=fill(row,pending,ticker,ledger);pending=None
        position[row.bar]=float(active is not None)
    if pending is not None and horizon>=pd.Timestamp(pending[0]['signal_date'])+pd.Timedelta(hours=19):pending[1]['status']='expired'
    return position,pd.DataFrame(decisions,columns=DECISIONS),pd.DataFrame(ledger,columns=LEDGER),pd.DataFrame(orders,columns=ORDERS)


def execute(cache,generated,horizon):
    positions={};parts=[[],[],[]]
    for ticker in sorted(cache.raw):
        raw=cache.raw[ticker]
        if cache.error is not None:raw=raw.loc[raw.vremya<cache.error[0]].copy()
        x,*tables=simulate(raw,generated['events'].loc[generated['events'].ticker==ticker],ticker,horizon)
        positions[ticker]=x
        for group,table in zip(parts,tables):
            if len(table):group.append(table)
    output=[pd.concat(group,ignore_index=True) if group else pd.DataFrame(columns=cols)
        for group,cols in zip(parts,(DECISIONS,LEDGER,ORDERS))]
    output[0]['selected']=output[0].selected.astype(bool)
    return positions,*output
