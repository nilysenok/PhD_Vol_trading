"""A02: validate warm history per producer, retain strict measured-period joins."""
import math
import pandas as pd
from revision_market_check_core import need,stamp,iso,START,END
from revision_market_check_signals import F,ledger_links,key as old_key


def key(i,row,event=False):
    if i<4 and not event:need(row.route=='NIGHT','C124 actual route must be NIGHT')
    return old_key(i,row,event)


def mapping(i,frame,event=False):
    result={}
    for r in frame.itertuples():
        k=key(i,r,event);need(k not in result,'Duplicate source key');result[k]=r
    return result


def validate_events(i,events,frames):
    for e in events.values():
        t=str(e.ticker);need(t in frames,'Unknown event ticker');s=stamp(e.signal_time);start=stamp(e.signal_start);b=frames[t];j=pd.DatetimeIndex(b.vremya).get_indexer([s-pd.Timedelta(minutes=10)])[0]
        need(j>=0 and int(e.bar)==j and start==stamp(b.vremya.iloc[j]),'Event raw bar/start mismatch')
        need(stamp(e.signal_date)==s.normalize() and pd.Timestamp('2014-01-01')<=s<END,'Event period/date')
        if i<4:need(e.reason=='ready' and s==s.normalize()+pd.Timedelta(minutes=1070),'C124 event must be NIGHT17:50')


def inventories(i,tables,frames):
    events=mapping(i,tables['events'],True);decisions=mapping(i,tables['decisions']);orders=mapping(i,tables['orders'])
    if i<4:
        for r in tables['ledger'].itertuples():need(r.route=='NIGHT','C124 ledger actual route')
    fills=ledger_links(i,tables,frames);validate_events(i,events,frames);measured={k:e for k,e in events.items() if stamp(e.signal_time)>=START};warm=set(events)-set(measured)
    if i<4:
        need(set(decisions)==set(measured),'C124 R source inventory');need(not (set(orders)&warm) and not (set(fills)&warm),'C124 warm execution')
    else:
        need(set(decisions)==set(events),'C125+ full source inventory')
        for k in warm:need(not bool(decisions[k].selected) and decisions[k].reason=='warmup' and k not in orders and k not in fills,'C125+ warm selection/order/fill')
    need(set(orders)<=set(decisions) and set(fills)<=set(decisions),'Orphan order/ledger source')
    for k,d in decisions.items():
        e=events[k];need(str(d.ticker)==str(e.ticker) and stamp(d.decision_time)==stamp(e.signal_time),'Decision source ticker/clock')
        if i>=4:need(int(d.bar)==int(e.bar) and d.action=='source','Decision source bar/action')
    for k,o in orders.items():
        e=events[k];need(str(o.ticker)==str(e.ticker),'Order ticker mismatch')
        if i>=4:need(int(o.bar)==int(e.bar),'Order source bar mismatch')
    for k,items in fills.items():
        for r in items.values():need(str(r.ticker)==str(events[k].ticker),'Ledger source ticker mismatch')
    return measured,decisions,orders,fills


def observed(i,e,d,o,transition,frame,horizon):
    t=str(e.ticker);signal=stamp(e.signal_time);route='day' if e.reason=='day' else 'night';times=pd.DatetimeIndex(frame.vremya);j=int(e.bar);selected=int(bool(d.selected))
    need(bool(o is not None)==bool(selected),'Order selection mismatch');status='none' if o is None else str(o.status);need(status in ('none','filled','div','expired','pending'),'Order status')
    start=signal if route=='day' else signal.normalize()+pd.Timedelta(minutes=1100);end=signal.normalize()+pd.Timedelta(minutes=1070 if route=='day' else 1140);n=times.searchsorted(start)
    available=n<len(times) and times[n]<end and times[n].normalize()==signal.normalize();opportunity='available' if available else 'pending' if horizon<end else 'expired';entry=transition.get('entry');exit=transition.get('exit')
    need((entry is not None)==(status=='filled'),'Filled source mismatch');need(exit is None or entry is not None,'Orphan sale')
    wait=math.log(float(frame.open.iloc[n])/float(frame.close.iloc[j])) if available else None;fill=None
    if selected:
        actual='div' if available and bool(frame.zapret_div.iloc[n]) else 'filled' if available else opportunity;need(status==actual,'Order/O1 outcome mismatch')
        actual_bar=int(o.bar if i<4 else o.open_bar);need(actual_bar==(int(n) if available else -1),'Order actual open bar mismatch')
    if entry is not None:
        need(available and int(entry.bar)==n and stamp(entry.timestamp)==times[n],'Entry not on O1');fill=math.log(float(entry.price)/float(frame.open.iloc[n]))
    return dict(i=i,t=t,signal=iso(signal),route=route,reason=str(d.reason),selected=selected,status=status,opportunity=opportunity,entry=iso(None if entry is None else entry.timestamp),exit=iso(None if exit is None else exit.timestamp),wait=wait,fill=fill)


def signals(i,tables,frames):
    events,decisions,orders,fills=inventories(i,tables,frames);horizon=max(stamp(b.vremya.max()) for b in frames.values())+pd.Timedelta(minutes=10)
    return pd.DataFrame([observed(i,e,decisions[k],orders.get(k),fills.get(k,{}),frames[str(e.ticker)],horizon) for k,e in events.items()],columns=F)
