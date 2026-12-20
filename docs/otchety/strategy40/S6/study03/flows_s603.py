"""Reconcile each ledger with the common rights, orders and own clocks."""
import math
import pandas as pd
import numpy as np
from envelope import require

STEP=pd.Timedelta(minutes=10)
COLUMNS=("i den source_id state decision allowed selected reason own entry exit wait opening price "
         "volume gap exit_gap active_at_1750 active_at_1820").split()


def flow(name,books,rights):
    def group(key):
        table=books[key]
        require(not table.source_id.duplicated().any(),"duplicate "+key)
        return {r.source_id:r for r in table.itertuples()}
    orders=group("orders")
    decisions=group("decisions")
    events=group("events")
    positions={k:f.reset_index(drop=True) for k,f in books["positions"].groupby("ticker")}
    times={t:pd.DatetimeIndex(p.vremya) for t,p in positions.items()}
    edge=max(t[-1] for t in times.values())+STEP
    transitions={(t,j) for t,p in positions.items() for j in np.flatnonzero(np.diff(p.position,prepend=0.))}
    moves={}
    for e in books["ledger"].itertuples():
        t=e.ticker
        j=e.bar
        transitions.remove((t,j))
        require((e.source_id,e.x) not in moves and e.x==positions[t].position.iat[j] and
                e.timestamp==times[t][j] and positions[t].open.iat[j]==e.price,"movement")
        moves[e.source_id,e.x]=e.timestamp
    require(not transitions,"orphan position")
    rows=[]
    for r in rights.itertuples():
        t,d,k=r.ticker,r.den,(r.ref_id if name=="REF" else r.source_id)
        b,ts=positions[t],times[t]
        at=d+pd.Timedelta(minutes=1070) if name=="REF" else r.at
        allowed=bool(getattr(r,name))
        blocked,selected,own="filtered",False,"none"
        event=events.pop(k,None)
        decision=decisions.pop(k,None)
        require(allowed==(event is not None)==(decision is not None),"events and rights")
        if allowed:
            require(event.signal_time==at==decision.decision_time and event.ticker==t==decision.ticker
                    and at==ts[event.bar]+STEP,"decision time")
            blocked,selected=decision.reason,bool(decision.selected)
        require(selected==getattr(r,"select_"+name),"agreement on selection")
        end=d+pd.Timedelta(minutes=1140)
        anchor=d+pd.Timedelta(minutes=1070)
        start=d+pd.Timedelta(minutes=1100)
        j=ts.searchsorted(start)
        available=j<len(ts) and ts[j]<end
        horizon=edge if name=="REF" else ts[-1]+STEP
        status=("div" if b.zapret_div.iat[j] else "filled") if available else (
                "pending" if horizon<end else "expired")
        order=orders.pop(k,None)
        if selected:
            require(order is not None and order.open_bar==(j if available else -1)
                    and order.status==status,"order clock")
            own=order.status
        else:
            require(order is None,"orphan order")
        entry=moves.pop((k,1.),None)
        sale=moves.pop((k,0.),None)
        require((entry is not None)==(own=="filled")==bool(getattr(r,"fill_"+name)) and
                (entry is None or entry==ts[j]),"entry")
        if entry is not None:
            threshold=d+pd.Timedelta(days=1,minutes=610)
            while threshold.dayofweek>=5:
                threshold+=pd.Timedelta(days=1)
            exit_index=ts.searchsorted(threshold)
            require(sale==(ts[exit_index] if exit_index<len(ts) else None),"exit time")
        else:
            require(sale is None,"exit without entry")
        def active(z):
            loc=ts.searchsorted(z)
            return int(loc>0 and b.position.iat[loc-1]>0.)
        rows.append((t,d,r.source_id,r.state,at,allowed,selected,blocked,own,entry,sale,
                     math.log(b.open.iat[j]/r.C46) if available and pd.notna(r.C46) else None,
                     ts[j] if available else None,b.open.iat[j] if available else None,
                     b.volume.iat[j] if available else None,
                     math.log(b.open.iat[j]/b.close.iat[j-1]) if entry is not None else None,
                     math.log(b.open.iat[exit_index]/b.close.iat[exit_index-1]) if sale is not None else None,
                     active(anchor),active(start)))
    require(not orders and not moves and all(e.signal_time.year==2014 for e in events.values())
            and all(not d.selected and d.decision_time.year==2014 for d in decisions.values()),"orphan trade")
    frame=pd.DataFrame(rows,columns=COLUMNS)
    for k in ("entry","exit","opening","decision","den"):
        frame[k]=pd.to_datetime(frame[k])
    for k in ("wait","price","volume","gap","exit_gap"):
        frame[k]=frame[k].astype(float)
    require(len(frame)==len(rights),"flow coverage")
    return frame
