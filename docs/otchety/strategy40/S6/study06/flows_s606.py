"""Reconcile both sessions with saved rights, the ledger, and each paper's observable clock."""
from math import log,fsum
import numpy as np
import pandas as pd
from envelope import require

STEP=pd.Timedelta(minutes=10)
MIN=pd.Timedelta(minutes=1)
TIMES="den decision opening entry exit cap triggered due".split()
VALUES="wait price volume gap exit_gap hold delay dividends commission".split()
COLUMNS=("i den source_id session state decision allowed selected reason own common opening entry exit "
         "cap triggered due live_day sold submitted prior active_at_1750 active_at_1820 closed_same "
         "beyond_time over6 weekdays").split()+VALUES


def campaign(p,t,at,source,session,b,ts,i,entry,sale,item):
    d=at.normalize()
    cap=d+1040*MIN if session=="DAY" else d+pd.offsets.BDay(1)+610*MIN
    require(entry.cap==cap and entry.reason=="entry","ledger cap")
    edge=d+pd.offsets.BDay(6)+600*MIN
    if item is not None:
        require((item.ticker,item.session,item.entry_bar,item.entered,item.cap,item.sixth,item.own)==
                (t,session,i,ts[i],cap,edge,ts[-1]+STEP),"campaign")
        require(item.trigger_bar==-1 and pd.isna(item.triggered),"no trigger")
    due=cap
    j=ts.searchsorted(due)
    sold=ts[j] if j<len(ts) else None
    require((sale is None)==(sold is None) and (sale is None or
            (sale.timestamp==sold and sale.cap==due and sale.reason=="cap")),"sale")
    last=ts[-1]+STEP if sold is None else sold
    days=int(np.busday_count(d.date()+pd.Timedelta(days=1),last.date()+pd.Timedelta(days=1)))
    if item is not None:
        require((item.due,item.weekdays,item.over6,item.beyond_time,item.exit_bar)==
                (due,days,days>6,last>edge,j if sold is not None else -1) and
                (pd.isna(item.sold_at) if sold is None else item.sold_at==sold),"expiry and censor")
    # Use the last observed close by the signal/cap. Never use the body of the sale bar.
    split=ts.searchsorted(cap-STEP,side="right")-1
    require(i<=split<j,"unobserved exit mark")
    price=float(b.close.iat[split])
    end=float(b.open.iat[j]) if sold is not None else float(b.close.iat[-1])
    hold=log(price/b.open.iat[i])
    delay=log(end/price)
    div=fsum(.87*v for v in b["div"].to_numpy()[i+1:j+1])
    commission=.0005*(1+int(sold is not None))
    gap=log(b.open.iat[j]/b.close.iat[j-1]) if sold else None
    return (ts[i],sold,cap,None,due,sold is not None and sold.normalize()==d,last>edge,days>6,
            days,gap,hold,delay,div,commission)


def reconcile_moves(books,positions):
    transitions={(t,j) for t,p in positions.items() for j in np.flatnonzero(np.diff(p.position,prepend=0.))}
    moves={}
    sold=set()
    for e in books["ledger"].itertuples():
        t=e.ticker
        j=e.bar
        transitions.remove((t,j))
        require((e.source_id,e.x) not in moves and e.x==positions[t].position.iat[j] and
                e.timestamp==positions[t].vremya.iat[j] and positions[t].open.iat[j]==e.price and
                e.fee==.0005 and e.old_x==1-e.x and e.delta_x==e.x-e.old_x,"movement")
        moves[e.source_id,e.x]=e
        if not e.x:
            sold.add((t,e.timestamp))
    require(not transitions,"orphan position")
    return moves,{(t,d.normalize()):d for t,d in sold}


def flow(name,books,rights):
    def group(key):
        table=books[key]
        require(not table.source_id.duplicated().any(),"duplicate "+key)
        return {r.source_id:r for r in table.itertuples()}
    ref=name=="REF"
    sessions=("NIGHT",) if ref else (("DAY","NIGHT") if name.startswith("E_") else ("DAY",))
    orders,decisions,events=map(group,("orders","decisions","events"))
    trades=group("campaigns") if not ref else {}
    pos={k:f.reset_index(drop=True) for k,f in books["positions"].groupby("ticker")}
    times={t:pd.DatetimeIndex(p.vremya) for t,p in pos.items()}
    edge=max(t[-1] for t in times.values())+STEP
    moves,sales=reconcile_moves(books,pos)
    rows=[]
    previous={}
    cache={}
    for t,b in pos.items():
        clock=times[t]
        days=pd.DatetimeIndex(rights.den.unique())
        offsets=(690,1070,1100,700,1100)
        loc=[clock.searchsorted(days+q*MIN) for q in offsets]
        keys=b.position.to_numpy()
        occupied=[(k>0)&(keys[np.maximum(0,k-1)]>0) for k in loc[:3]]
        cache[t]=dict(zip(days,zip(*occupied,*loc[3:])))
    for r in rights.itertuples(index=False):
        t,d=r.ticker,r.den
        b,ts=pos[t],times[t]
        opening,early,late,at_day,at_night=cache[t][d]
        for stage in sessions:
            day=stage=="DAY"
            k=r.source_id if day else r.ref_id
            at=r.at if day else d+1070*MIN
            allowed=bool(getattr(r,name) if day else r.REF)
            event,decision=events.pop(k,None),decisions.pop(k,None)
            require(allowed==(event is not None)==(decision is not None),"rights")
            selected=getattr(r,("select_" if day else "ask_night_")+name)
            purchased=getattr(r,("fill_" if day else "night_")+name)
            live=opening if day else early
            sold=(t,d) in sales and sales[t,d]<at
            submitted=not day and not ref and getattr(r,"select_"+name)
            flags=(live and previous[t]=="DAY",sold,submitted,live and previous[t]=="NIGHT")
            if day:
                require((not live and not sold)==getattr(r,"free_"+name),"occupancy")
            label="filtered"
            if allowed:
                require(event.signal_time==at==decision.decision_time and event.ticker==t==decision.ticker
                        and (ref or (event.session==decision.action==stage))
                        and at==ts[event.bar]+STEP and selected==decision.selected== (not any(flags)),"decision")
                label=decision.reason
                if ref:
                    require(label==("selected" if selected else "occupied_or_closed_day"),"REF reason")
                else:
                    order_names=("holding_day","sold","submitted","holding_night")
                    require((decision.live_day,decision.sold,decision.submitted,decision.prior)==flags and
                            label==next((n for n,flag in zip(order_names,flags) if flag),"selected"),"priority")
            start=d+(700 if day else 1100)*MIN
            end=d+(710 if day else 1140)*MIN
            j=at_day if day else at_night
            available=j<len(ts) and ts[j]<end and (not day or ts[j]==start)
            own=common="none"
            order=orders.pop(k,None)
            require(selected==(order is not None),"order")
            if selected:
                def status(bound):
                    return ("div" if b.zapret_div.iat[j] else "filled") if available else (
                           "pending" if bound<end else "expired")
                own,common=status(edge if ref else ts[-1]+STEP),status(edge)
                require(order.open_bar==(j if available else -1) and order.status==own and
                        (ref or (order.first,order.stop,order.common_status)==(start,end,common)),"order clock")
            buy,sale=moves.pop((k,1.),None),moves.pop((k,0.),None)
            trade=trades.pop(k,None)
            require((buy is not None)==(own=="filled")==purchased and
                    (trade is not None)==(purchased and not ref),"entry")
            if purchased:
                require(buy.timestamp==ts[j] and (sale is None or buy.ticker==sale.ticker==t),"fill")
                previous[t]=stage
                result=campaign(name,t,at,event,stage,b,ts,j,buy,sale,trade)
                gap=log(b.open.iat[j]/b.close.iat[j-1])
            else:
                require(sale is None,"orphan exit")
                result=(None,)*5+(False,False,False,0)+(None,)*5
                gap=None
            when,price,vol=(ts[j],b.open.iat[j],b.volume.iat[j]) if available else (None,None,None)
            wait=log(price/b.close.iat[event.bar]) if available and allowed else None
            rows.append((t,d,r.source_id,stage,r.state,at,allowed,selected,label,own,common,when,*result[:5],
                         *flags,early,late,*result[5:9],wait,price,vol,gap,*result[9:]))
    require(not orders and not trades and not moves and all(e.signal_time.year==2014 for e in events.values())
            and all(not d.selected and d.decision_time.year==2014 for d in decisions.values()),"orphan trade")
    frame=pd.DataFrame(rows,columns=COLUMNS)
    for k in TIMES:
        frame[k]=pd.to_datetime(frame[k])
    for k in VALUES:
        frame[k]=frame[k].astype(float)
    require(len(frame)==len(rights)*len(sessions) and not frame.duplicated(["source_id","session"]).any(),"flow")
    return frame
