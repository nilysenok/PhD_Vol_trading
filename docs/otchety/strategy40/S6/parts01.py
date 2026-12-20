"""Reconcile the continuous financial calendar with separate K and full W5 lists."""
from collections import defaultdict
from math import fsum,isclose
import numpy as np
import pandas as pd

from units01 import require
from screen01 import SYMBOLS,YEARS

START = pd.Timestamp("2015-01-01")
TURN = pd.Timestamp("2019-01-01")
STOP = pd.Timestamp("2021-12-31")
ZERO = pd.Timedelta(0)
FIELDS = ["ticker","vhod","vyhod","rezultat"]
RANKS = ["part","ticker","vhod","day","value","rank","removed","mark","carry"]


def near(x,y):
    return isclose(x,y,abs_tol=1.e-12,rel_tol=1.e-10)


def inputs(tables):
    calendar = pd.DatetimeIndex(tables["source_calendar"].date)
    require(calendar.tz is None and calendar.normalize().equals(calendar) and
            calendar.is_unique and calendar.is_monotonic_increasing and not calendar.hasnans and
            calendar.min()>=pd.Timestamp("2014-01-01") and calendar.max()<STOP,"calendar")
    dates = calendar[calendar>=START]
    require(set(dates.year)==set(YEARS),"years")
    rates = tables["rate"].set_index("date").rate
    require(rates.index.is_unique and rates.index.tz is None,"rate calendar")
    rates = rates.reindex(dates)
    require(np.isfinite(rates).all(),"rate")
    source = tables["dni"]
    d = source.loc[source.den>=START,["ticker","den","net","eksp"]].copy()
    require(d.den.isin(dates).all() and set(d.ticker)==set(SYMBOLS)
            and not d.duplicated(["ticker","den"]).any() and np.isfinite(d[["net","eksp"]]).all().all()
            and d.eksp.between(0,1).all(),"days")
    # Each financial day must be explicitly present for every actual own observation.
    pos = tables["positions"]
    keys = pos.loc[pos.vremya>=START,["ticker","vremya"]].copy()
    keys["den"] = keys.pop("vremya").dt.normalize()
    true = pd.MultiIndex.from_frame(keys.drop_duplicates())
    d = d.set_index(["ticker","den"]).sort_index()
    require(true.isin(d.index).all() and d.loc[~d.index.isin(true)].eq(0.).all().all(),"missing accrual")
    require(pd.DatetimeIndex(true.get_level_values("den").unique()).sort_values().equals(dates),"union")
    t = tables["trades"][FIELDS].copy()
    if t.empty:
        t["rezultat"] = t.rezultat.astype(float)
    for name in ("vhod","vyhod"):
        t[name]=pd.to_datetime(t[name])
    require(t.vhod.notna().all() and t.vhod.dt.normalize().isin(dates).all() and
            t.ticker.isin(SYMBOLS).all() and np.isfinite(t.rezultat).all()
            and (t.vyhod.isna() | ((t.vyhod>t.vhod)&t.vyhod.dt.normalize().isin(dates))).all()
            and not t.duplicated(["ticker","vhod"]).any(),"trade keys")
    return d,t.sort_values(["ticker","vhod"]).reset_index(drop=True),dates,rates


def split_author(d,t,dates,rates):
    all_days = pd.MultiIndex.from_product([SYMBOLS,dates],names=["ticker","den"])
    panel = d.reindex(all_days,fill_value=0.).reset_index()
    rf = rates * dates.to_series().diff().dt.days.fillna(1.)/365
    panel["X"] = panel.net - panel.eksp * panel.den.map(rf)
    panel["K"] = panel.net.copy()
    records = []
    for name,group in t.groupby("ticker"):
        money = d.loc[name].net
        previous = None
        for r in group.itertuples():
            first = r.vhod.normalize()
            last = r.vyhod.normalize() if pd.notna(r.vyhod) else money.index[-1]
            require(first in money and last in money and (previous is None or first>previous),"overlap")
            previous = last
            paid = money.loc[first:last]
            require(near(fsum(paid),r.rezultat),"trade reconciliation")
            part = "R1" if first<TURN else "R2"
            crosses = first<TURN<=last
            keep = paid.loc[paid.index<TURN] if crosses else paid
            remaining = fsum(paid.loc[paid.index>=TURN]) if crosses else 0.
            value = fsum(keep) if crosses else r.rezultat
            require(near(value+remaining,r.rezultat),"carry identity")
            records.extend([("R",name,r.vhod,last,r.rezultat,pd.isna(r.vyhod),0.),
                            (part,name,r.vhod,keep.index[-1],value,crosses or pd.isna(r.vyhod),remaining)])
    cols = "part ticker vhod day value mark carry".split()
    ranked = pd.DataFrame(records,columns=cols).sort_values(["part","value","vhod","ticker"],
                                                            ascending=[True,False,True,True],kind="stable")
    ranked["rank"] = ranked.groupby("part").cumcount()+1
    counts = {p:min(n,max(1,round(.05*n))) for p,n in ranked.part.value_counts().items()}
    ranked["removed"] = ranked["rank"] <= ranked.part.map(counts)
    items = ranked.loc[(ranked.part!="R")&ranked.removed].set_index(["ticker","day"])
    require(items.index.is_unique,"double deduction")
    keys = pd.MultiIndex.from_frame(panel[["ticker","den"]])
    panel["K"] -= items.value.reindex(keys,fill_value=0.).to_numpy(float)
    return panel,ranked[RANKS].reset_index(drop=True)


def split_independent(d,t,dates,rates):
    net = {k:v.net for k,v in d.iterrows()}
    rows = []
    for r in t.itertuples():
        start = r.vhod.normalize()
        end = r.vyhod.normalize() if pd.notna(r.vyhod) else d.loc[r.ticker].index.max()
        rows.append((r.ticker,start,end,r.vhod,r.rezultat,pd.isna(r.vyhod)))
    by_id = defaultdict(list)
    for symbol,start,end,entry,goal,open_tail in rows:
        by_id[symbol].append((start,end,entry,goal,open_tail))
    group = defaultdict(list)
    data = {}
    for symbol in SYMBOLS:
        trades = iter(by_id[symbol])
        current = next(trades,None)
        held = False
        head,tail = [],[]
        latest = None
        yesterday = None
        for day in dates:
            key = symbol,day
            delta = (day-yesterday).days if yesterday is not None else 1
            yesterday = day
            value = net.get(key,0.)
            exposure = d.at[key,"eksp"] if key in net else 0.
            data[key] = [value,exposure,value-exposure*(float(rates.at[day])*delta/365),value]
            if current is not None and current[0]==day:
                require(key in net,"unpriced purchase")
                held=True
            if not held:
                require(value==0 and exposure==0,"unassigned payment")
                continue
            begin,end,when,total,pending = current
            first_part = begin<TURN
            if first_part and day>=TURN:
                tail.append(value)
            else:
                head.append(value)
                if key in net:
                    latest=day
            if day==end:
                require(key in net and near(fsum(head+tail),total),"closing mark")
                amount = fsum(head) if tail else total
                group["R"].append((symbol,when,end,total,pending,0.))
                group["R1" if first_part else "R2"].append((symbol,when,latest,amount,
                                                              pending or bool(tail),fsum(tail)))
                current,held = next(trades,None),False
                require(current is None or current[0]>day,"double booking")
                head,tail = [],[]
        require(current is None,"unobserved campaign")
    ranked = []
    for name in sorted(group):
        order = sorted(group[name],key=lambda q:(-q[3],q[1],q[0]))
        cutoff = max(1,round(len(order)*.05))
        for rank,(ticker,at,day,v,mark,carry) in enumerate(order,1):
            ranked.append((name,ticker,at,day,v,rank,rank<=cutoff,mark,carry))
            if rank<=cutoff and name!="R":
                data[ticker,day][3] -= v
    out = pd.DataFrame([(s,day,*v) for (s,day),v in data.items()],columns="ticker den net eksp X K".split())
    return out,pd.DataFrame(ranked,columns=RANKS)


def reconcile(tables,role):
    d,t,dates,rates = inputs(tables)
    method = {"author":split_author,"independent":split_independent}[role]
    panel,ranks = method(d,t,dates,rates)
    official = tables["best5_selected"]
    global_list = ranks.loc[(ranks.part=="R")&ranks.removed].reset_index(drop=True)
    require(len(official)==len(global_list),"official size")
    for x,y in zip(official.itertuples(),global_list.itertuples()):
        require((x.ticker,x.vhod,x.deduction_day)==(y.ticker,y.vhod,y.day) and near(x.rezultat,y.value),
                "official list")
    require(near(fsum(panel.net),fsum(t.rezultat)),"net completeness")
    for part,select in [("R1",panel.den<TURN),("R2",panel.den>=TURN)]:
        own = ranks.loc[ranks.part==part]
        carry = ranks.loc[ranks.part=="R1","carry"] if part=="R2" else []
        require(near(fsum(panel.loc[select,"net"]),fsum(own.value)+fsum(carry)),"boundary net")
        require(near(fsum(panel.loc[select,"K"]),fsum(own.loc[~own.removed,"value"])+fsum(carry)),
                "boundary K")
    return panel,ranks
