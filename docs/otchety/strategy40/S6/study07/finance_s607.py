"""Financial-date allocation and simultaneous order reserves for the fixed 17 slots."""
from math import fsum
from collections import defaultdict
import pandas as pd
import numpy as np
from source_s607 import NAMES,require

FIELDS="gn gi b dv fee rf net xs".split()


def portfolios(primary):
    d=primary["D"].copy()
    d["date"]=pd.to_datetime(d.d)
    require(not d.duplicated(["i","t","d"]).any(),"financial keys")
    money=primary["T"].copy()
    money["entry"]=pd.to_datetime(money.entry)
    money["exit"]=pd.to_datetime(money.exit)
    money["path"]=money.i.map(dict(enumerate(NAMES)))
    fills=primary["F"].loc[primary["F"].entry.notna()].copy()
    fills=fills.rename(columns={"i":"t"}).merge(money,on=["path","t","entry","exit"],validate="one_to_one")
    require(len(fills)==len(money) and not fills.duplicated(["path","t","den"]).any(),"trades")
    d["id"]=-1
    ids=d.id.to_numpy().copy()
    paths={(i,t):g for (i,t),g in fills.groupby(["i","t"])}
    for key,book in d.groupby(["i","t"]):
        days=pd.DatetimeIndex(book.date)
        require(days.is_monotonic_increasing,"date order")
        if key not in paths:
            continue
        tape=paths.pop(key)
        for r in tape.itertuples():
            first=days.searchsorted(r.den)
            end=len(days) if pd.isna(r.exit) else days.searchsorted(r.exit.normalize(),side="right")
            slots=book.index[first:end]
            require(len(slots)>0 and days[first]==r.den and (ids[slots]<0).all(),"exclusive holding")
            ids[slots]=r.Index
    require(not paths,"entry without panel")
    d["id"]=ids
    require(not d.loc[d.id<0,FIELDS].ne(0.).any().any(),"unassigned payment")
    active=d.loc[d.id>=0].copy()
    active["session"]=active.id.map(fills.session)
    active["prompt"]=active.id.map((fills.session=="DAY")&fills.exit.eq(fills.cap)).astype(bool)
    active["part"]=np.where(active.date.dt.year<2019,"R1","R2")
    active["path"]=active.id.map(fills.path)
    amounts=active.groupby("id")[FIELDS].agg(fsum).reindex(fills.index)
    for k in ("fee","net","xs"):
        require((abs(fills[k]-amounts[k])<=2.e-12).all(),"daily trade amount")
    for k in set(FIELDS)-set(fills):
        fills[k]=amounts[k]
    fills["part"]=np.where(fills.den.dt.year<2019,"R1","R2")
    fills["gross"]=fills.net+fills.fee
    fills["prompt"]=(fills.session=="DAY")&fills.exit.eq(fills.cap)
    return fills,active


def rates(x):
    n=len(x)
    cost=fsum(x.fee)
    total=fsum(x.net)
    gross=total+cost
    stake=fsum(x.rf)
    sides=n+int(x.exit.notna().sum())
    require(abs(.0005*sides-cost)<=2.e-12 and
            abs(fsum(fsum(x[k]) for k in FIELDS[:4])-gross)<=2.e-12,"fee and gross")
    out=dict(buys=n,sides=sides,dates=x.den.nunique(),papers=x.t.nunique(),
             closed=int(x.exit.notna().sum()),days=int(x.weekdays.sum()),
             **{k:fsum(x[k])/17 for k in FIELDS})
    for k,v in (("unit",gross),("paid",cost),("hurdle",cost+stake)):
        out[k]=10000*v/n if n else None
    out["breakeven"]=10000*(gross-stake)/sides if sides else None
    for extra in (1,5):
        out["stress"+str(extra)]=(total-stake-extra*sides/10000)/17
    return out


def attribution(fills,active,family):
    timing=[]
    totals=[]
    thresholds=[]
    for p in NAMES:
        book=fills[fills.path==p]
        finance=active[active.path==p]
        for part in ("R","R1","R2"):
            f=book if part=="R" else book[book.part==part]
            d=finance if part=="R" else finance[finance.part==part]
            for label in ("all","DAY","NIGHT","prompt"):
                def choose(x):
                    if label=="all":
                        return x
                    return x[x.prompt] if label=="prompt" else x[x.session==label]
                group=choose(f)
                timed=choose(d)
                row=dict(path=p,part=part,group=label,**rates(group))
                row.update({"daily_"+k:fsum(timed[k])/17 for k in FIELDS})
                totals.append(row)
                key=p+":"+part
                if key in family["earnings"] and label in ("DAY","prompt"):
                    for k,name in (("net","net"),("xs","X")):
                        require(abs(row["daily_"+k]-family["earnings"][key][label.lower()+"_"+name])
                                <=2.e-12,"allocation")
            if p.startswith("E_"):
                ref=active[active.path=="REF"]
                if part!="R":
                    ref=ref[ref.part==part]
                count=int((f.session=="DAY").sum())
                adjust=dict(path=p,part=part,day_buys=count)
                for k in FIELDS:
                    z=d[d.session=="DAY"]
                    day=fsum(z[k])
                    evening=fsum(d.loc[d.session=="NIGHT",k])-fsum(ref[k])
                    delta=fsum(d[k])-fsum(ref[k])
                    require(abs(delta-day-evening)<=2.e-12,"evening change")
                    adjust.update({k+"_day":day/17,k+"_night":evening/17,k+"_delta":delta/17})
                    if k in ("net","xs"):
                        adjust["add_"+k]=-delta*10000/count if count else None
                if p+":"+part in family["earnings"]:
                    require(abs(adjust["net_delta"]-family["earnings"][p+":"+part]["vs_REF"])<=2.e-12,"vs REF")
                thresholds.append(adjust)
        day=book.loc[book.session=="DAY"].copy()
        day["sale"]=np.select([day.exit.isna(),day.prompt,~day.closed_same,
                               day.exit.lt(day.den+pd.Timedelta(minutes=1070))],
                              ["censored","prompt","next","before_1750"],default="from_1750")
        for (part,label),g in day.groupby(["part","sale"]):
            if label=="prompt":
                require(g.gn.eq(0.).all(),"night gap at deadline")
            timing.append(dict(path=p,part=part,sale=label,**rates(g),
                               **{k:fsum(g[k].dropna()) for k in ("hold","delay","exit_gap")}))
    return dict(amounts=pd.DataFrame(totals),evening=pd.DataFrame(thresholds),
                sales=pd.DataFrame(timing,columns=["path","part","sale",*rates(fills.iloc[:0]),"hold","delay","exit_gap"]))


def deposits(flow,fills):
    """Unit principal returned on sale with realized net. No credit for pending sales or marked gains."""
    out=[]
    for p in NAMES:
        f=flow[(flow.path==p)&flow.selected]
        money=fills[fills.path==p]
        sales=defaultdict(list)
        for r in money.itertuples():
            if pd.notna(r.exit):
                sales[r.exit].append(1.0005+r.net)
        for r in f.loc[f.own!="filled"].itertuples():
            expiry=r.den+pd.Timedelta(minutes=770 if r.session=="DAY" else 1140)
            if r.own!="pending":
                sales[r.opening if r.own=="div" else expiry].append(1.0005)
        dates=f.groupby("decision").size().to_dict()
        cash=17.
        records=[]
        for at in sorted(set(sales)|set(dates)):
            # An order at a close is committed before the next raw opening, even at the same timestamp.
            requested=dates.get(at,0)
            before=cash
            cash-=1.0005*requested
            records.append(("R1" if at.year<=2018 else "R2",requested,before,cash))
            cash=fsum([cash,*sales.get(at,[])])
        pending=int((f.own=="pending").sum())
        open_count=int(money.exit.isna().sum())
        require(abs(cash-17+1.0005*(pending+open_count)-fsum(money.loc[money.exit.notna(),"net"]))
                <=2.e-9,"reserve identity")
        for part in ("R","R1","R2"):
            tape=[z for z in records if z[1] and (part=="R" or z[0]==part)]
            worst=min((r[3] for r in tape),default=None)
            out.append(dict(path=p,part=part,decisions=len(tape),requests=sum(r[1] for r in tape),
                       negative=sum(r[3]<0 for r in tape),lowest=worst/17 if tape else None,
                       deficit=max(0.,-worst)/17 if tape else None,final=cash/17 if part=="R" else None,
                       pending=pending if part=="R" else None,marked=open_count if part=="R" else None))
    return pd.DataFrame(out)
