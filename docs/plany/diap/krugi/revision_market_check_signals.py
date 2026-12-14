"""Independent event/decision/order/ledger joins; blocked opportunities remain observable."""
import math
import pandas as pd
from revision_market_check_core import need,close,stamp,iso,START,END
F='i t signal route reason selected status opportunity entry exit wait fill'.split()


def key(i,row,event=False):
    if i<4:return (str(row.ticker),stamp(row.signal_time if event else row.decision_time),'NIGHT')
    return str(row.source_id)


def mapping(i,frame,event=False):
    out={}
    for r in frame.itertuples():
        k=key(i,r,event);need(k not in out,'Duplicate event/source link');out[k]=r
    return out


def ledger_links(i,tables,frames):
    fills={};seen=set();expected=set()
    for t,b in frames.items():
        y=b.position.to_numpy(float);previous=0.
        for n,value in enumerate(y):
            if value!=previous:expected.add((t,n))
            previous=value
    for r in tables['ledger'].itertuples():
        t=str(r.ticker);j=int(r.bar);need(t in frames and 0<=j<len(frames[t]) and (t,j) not in seen,'Ledger raw key');seen.add((t,j));b=frames[t];y=float(b.position.iloc[j]);x=0. if j==0 else float(b.position.iloc[j-1])
        need(stamp(r.timestamp)==stamp(b.vremya.iloc[j]) and float(r.x)==y and y!=x,'Ledger state/clock');close(float(r.fee),.0005*abs(y-x));close(float(r.price),float(b.open.iloc[j]))
        if hasattr(r,'old_x'):need(float(r.old_x)==x,'Ledger previous state')
        k=key(i,r);pieces=fills.setdefault(k,{})
        which='entry' if y else 'exit';need(which not in pieces,'Multiple transitions per source');pieces[which]=r
    need(seen==expected,'Positions/ledger differ');return fills


def signals(i,tables,frames):
    events=mapping(i,tables['events'],True);decisions=mapping(i,tables['decisions']);orders=mapping(i,tables['orders']);fills=ledger_links(i,tables,frames)
    need(set(events)==set(decisions) and set(orders)<=set(events) and set(fills)<=set(events),'Source inventories differ')
    horizon=max(stamp(b.vremya.max()) for b in frames.values())+pd.Timedelta(minutes=10);output=[]
    for k,e in events.items():
        t=str(e.ticker);signal=stamp(e.signal_time);route='day' if e.reason=='day' else 'night';need(i>=4 or route=='night','Legacy daytime signal')
        b=frames[t];times=pd.DatetimeIndex(b.vremya);j=times.get_indexer([signal-pd.Timedelta(minutes=10)])[0];need(j>=0 and int(e.bar)==j,'Signal raw bar mismatch')
        d=decisions[k];need(str(d.ticker)==t and stamp(d.decision_time)==signal,'Decision clock mismatch');selected=int(bool(d.selected));o=orders.get(k);transition=fills.get(k,{})
        need(bool(o is not None)==bool(selected),'Order selection mismatch');status='none' if o is None else str(o.status);need(status in ('none','filled','div','expired','pending'),'Order status')
        start=signal if route=='day' else signal.normalize()+pd.Timedelta(minutes=1100);end=signal.normalize()+pd.Timedelta(minutes=1070 if route=='day' else 1140)
        n=times.searchsorted(start);available=n<len(times) and times[n]<end and times[n].normalize()==signal.normalize();opportunity='available' if available else 'pending' if horizon<end else 'expired'
        entry=transition.get('entry');exit=transition.get('exit');need((entry is not None)==(status=='filled'),'Filled source mismatch');need(exit is None or entry is not None,'Orphan sale')
        wait=math.log(float(b.open.iloc[n])/float(b.close.iloc[j])) if available else None;fill=None
        if selected:
            actual='div' if available and bool(b.zapret_div.iloc[n]) else 'filled' if available else opportunity
            need(status==actual,'Order/O1 outcome mismatch');open_bar=int(o.bar if i<4 else o.open_bar);need(open_bar==(int(n) if available else -1),'Order fill bar mismatch')
        if entry is not None:
            need(available and int(entry.bar)==n and stamp(entry.timestamp)==times[n],'Entry not on O1');fill=math.log(float(entry.price)/float(b.open.iloc[n]))
        if START<=signal<END:output.append(dict(i=i,t=t,signal=iso(signal),route=route,reason=str(d.reason),selected=selected,status=status,opportunity=opportunity,entry=iso(None if entry is None else entry.timestamp),exit=iso(None if exit is None else exit.timestamp),wait=wait,fill=fill))
    return pd.DataFrame(output,columns=F)
