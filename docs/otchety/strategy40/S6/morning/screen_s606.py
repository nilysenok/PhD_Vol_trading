"""Reconcile continuous books and split ranks before applying the predeclared tests."""
import math
import numpy as np
import pandas as pd
from coverage_s606 import NAMES,PAIRS,ACTIVE,MATCHES,rights,support,group
from events_s606 import require,YEARS,STEP
from screen01 import PARTS,kernel,axes_author,axes_peer,valid_key
from parts01 import reconcile
from matched_s606 import match
from balance_s606 import campaigns,combine
from duration_s606 import calendar


def collect(trades,panel,role):
    # No campaign can share a ticker-day with another one. Allocate the
    # whole financial path, including any accrual after the part boundary.
    when=panel.den
    if role=="author":
        tagged=panel[["ticker","den","net","X"]].copy()
        tagged["day"]=False
        tagged["prompt"]=False
        for symbol,g in trades.groupby("ticker"):
            slot=tagged.index[tagged.ticker==symbol]
            ts=pd.DatetimeIndex(when.loc[slot])
            for t in g.itertuples():
                ix=ts.searchsorted(t.vhod.normalize())
                stop=ts.searchsorted(t.vyhod.normalize(),side="right") if pd.notna(t.vyhod) else len(ts)
                require(ix<stop and ts[ix]==t.vhod.normalize(),"date interval")
                if t.vhod==ts[ix]+70*STEP:
                    tagged.loc[slot[ix:stop],"day"]=True
                    if t.vyhod==ts[ix]+104*STEP:
                        tagged.loc[slot[ix:stop],"prompt"]=True
        return tagged
    active={}
    for t in trades.itertuples():
        d=t.vhod.normalize()
        if d+pd.Timedelta(hours=11,minutes=40)==t.vhod:
            last=t.vyhod.normalize() if pd.notna(t.vyhod) else when.max()
            for date in pd.date_range(d,last):
                active[t.ticker,date]=t.vyhod==d+pd.Timedelta(hours=17,minutes=20)
    flag=[active.get((t,d)) for t,d in zip(panel.ticker,when)]
    return panel[["ticker","den","net","X"]].assign(day=[x is not None for x in flag],
                                                  prompt=[bool(x) for x in flag])


def earnings(paths,panels,role):
    out={}
    for path in ACTIVE:
        t=collect(paths[path]["trades"],panels[path],role)
        for part,years in PARTS.items():
            f=t[t.den.dt.year.isin(years)]
            item={}
            for tag in ("day","prompt"):
                for k in ("net","X"):
                    item[tag+"_"+k]=math.fsum(f.loc[f[tag],k])/17
            if path.startswith("E_"):
                ref=panels["REF"]
                other=ref[ref.den.dt.year.isin(years)]
                item["vs_REF"]=math.fsum([*f.net,*(-other.net)])/17
            else:
                for k in ("net","X"):
                    require(item["day_"+k]==math.fsum(f[k])/17,"day allocation")
            out[path+":"+part]=item
    return out


def analyze(books,role,total=None):
    paths={p:books[p]["primary"]["tables"] for p in NAMES}
    f=rights(paths,role)
    groups=support(f,role)
    panels,ranks={},[]
    holds=calendar(paths,role)
    charges=[]
    for p,item in paths.items():
        panels[p],rank=reconcile(item,role)
        ranks.append(rank.assign(path=p))
        charges.append(campaigns(p,item,rank,role,holds))
    ranked=pd.concat([x for x in ranks if len(x)] or ranks[:1],ignore_index=True)
    tape=combine(charges)
    stats=family(panels,role,total)
    stats["match"]=match(f,tape,role)
    for part in PARTS:
        for x,control in MATCHES:
            for side in ("left","right"):
                rec=stats["match"][f"{x}~{control}:{part}"]["all"][side]
                groups.append(group(x,control,part,"D_"+side,rec["dates"],rec["papers"],rec["buys"]))
    stats["long"]={p:int(holds.loc[holds.path==p,"over6"].sum()) for p in NAMES}
    stats["earnings"]=earnings(paths,panels,role)
    require(len(groups)==290,"mandatory tests")
    return dict(rights=f,support=pd.DataFrame(groups),ranks=ranked,holds=holds,charges=tape,
                panels=pd.concat([x.assign(path=p) for p,x in panels.items()],ignore_index=True)),stats

def family(panels,role,total=None):
    """Each native panel is 17 x financial dates. K already subtracts that part's top campaigns."""
    method = kernel(role)
    require(total is None or type(total) is int and total>=20978,"count")
    require(set(panels)==set(NAMES),"all twenty-five books")
    calendar = None
    vectors = {}
    for name in NAMES:
        d = panels[name]
        valid_key(d)
        axis = pd.DatetimeIndex(d.den.unique()).sort_values()
        require(set(axis.year)==set(YEARS) and (calendar is None or axis.equals(calendar))
                and len(d)==len(axis)*17,"calendar")
        calendar = axis
        require(all(d[f].dtype==np.dtype(float) for f in ("X","K"))
                and np.isfinite(d[["X","K"]].to_numpy()).all(),"money")
        vectors[name] = (axes_author if role=="author" else axes_peer)(d)
    rows = {}
    for a,b in PAIRS:
        for part in PARTS:
            for field in ("X","K"):
                key = f"S6-06:{a}~{b}:{part}:{field}"
                u,v = vectors[a][part,field],vectors[b][part,field]
                delta = [x-y for x,y in zip(u,v)]
                if role=="independent":
                    row = method.describe(delta)
                else:
                    row = dict(Y=method.margin(delta[:7]),P=method.margin(delta[7:]),
                               q=list(map(method.quantize,delta[:7])),
                               halves=[math.fsum(delta[:4]),math.fsum(delta[4:7])])
                for side in ("Y","P"):
                    obj = row[side]
                    obj["mass"] = list(map(abs,obj["values"]))
                    obj["changes"] = [j for j,x in enumerate(obj["drop"])
                                      if method.sign(x)!=method.sign(obj["total"])]
                require(abs(row["Y"]["total"]-row["P"]["total"])<=2e-12,"inconsistent axes")
                row["lhs"] = math.fsum(u[:7])*100
                row["rhs"] = math.fsum(v[:7])*100
                row["pp"] = row["Y"]["total"]*100
                require(abs(row["lhs"]-row["rhs"]-row["pp"])<=2e-10,"contrast sum")
                row["money"] = "PASS" if row["pp"]>0 else "REJECT"
                rows[key]=row
    require(len(rows)==124,"124 contrasts")
    grids = {}
    for count in (7,4):
        if role=="author":
            completed = []
            grid = method.grid(rows,count,completed)
            require(completed==sorted(rows),"contrast lost")
        else:
            grid = method.grid(rows,count)
        for key,row in grid["rows"].items():
            active = (4 if ":R1:" in key else 3) if count==7 else 2
            require(2**(count-active)<=row["n"]<=row["nmax"]<=grid["L"],"mask floor")
            row["current"] = None if total is None else min(grid["L"],total*row["n"])
        grids["B"+str(count)] = grid
    return dict(rows=rows,grids=grids,N=total)
