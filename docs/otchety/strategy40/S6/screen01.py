"""S6-01. In-memory coverage and the 36 predeclared simultaneous diagnostics."""
from collections import defaultdict
from hashlib import sha256
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

from units01 import UNIVERSE,require

NAMES = ("REF","N","RA","A","UB","B","HC","C")
PAIRS = (("A","RA"),("A","N"),("A","REF"),("B","UB"),("B","N"),("B","REF"),
         ("C","HC"),("C","N"),("C","REF"))
SYMBOLS = sorted(UNIVERSE)
YEARS = tuple(range(2015,2022))
PARTS = {"R1":YEARS[:4],"R2":YEARS[4:]}
PINS = {
    "author":"9fd193c65a6290c321230ddf48a4261392d73f340ecf61dca27febcf8ced5ef9",
    "independent":"e8779dbb9a838b616a7da7277ce27d2280dec79d11e343f5cecd6738f9c71e96",
}


def kernel(role):
    name = "revision_stats_" + {"author":"author","independent":"check"}[role]
    p = Path(__file__).resolve().parents[5]/"PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi"/(name+".py")
    body = p.read_bytes()
    require(sha256(body).hexdigest() == PINS[role],"statistic method")
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name,p))
    exec(compile(body,str(p),"exec"),mod.__dict__)
    return mod


def valid_key(frame):
    require(frame.columns.is_unique and not frame[["den","ticker"]].isna().any().any()
            and frame.ticker.isin(SYMBOLS).all() and not frame.duplicated(["den","ticker"]).any()
            and frame.den.dt.tz is None and frame.den.equals(frame.den.dt.normalize())
            and frame.den.between("2015-01-01","2021-12-30").all(),"invalid date or paper")


def checked_rights(frame):
    """One row per raw REF signal, with actual fills on separate named columns."""
    valid_key(frame)
    require(frame.state.isin(["READY","DISTANCE","NOT_READY","OUTSIDE_ANCHOR"]).all(),"state")
    for p in NAMES:
        require(frame[p].dtype == bool and frame["fill_"+p].dtype == bool
                and not (frame["fill_"+p] & ~frame[p]).any(),"impossible purchase")
    inside = frame.state != "OUTSIDE_ANCHOR"
    require(frame.REF.all() and frame.loc[~inside,list(NAMES)].all().all()
            and frame.N[inside].equals((frame.state[inside]=="READY")),"neutral predicate")
    for a,b in PAIRS:
        if b != "UB":
            require(not (frame[a] & ~frame[b]).any(),"nested filters")
    require(not (inside & frame.A & frame.C).any(),"A and C conflict")
    return frame.loc[inside]


def required(b):
    if b=="REF":
        return {"filled_both","filled_changed"}
    if b=="UB":
        return {"left","right","bought_left","bought_right"}
    return {"both","right"}


def support(frame,role):
    f = checked_rights(frame)
    rows = []
    for a,b in PAIRS:
        for period,years in PARTS.items():
            z = f[f.den.dt.year.isin(years)]
            if role=="author":
                p,q,e,h = z[a],z[b],z["fill_"+a],z["fill_"+b]
                indicators = dict(both=p&q,left=p&~q,right=q&~p,bought_left=p&~q&e,bought_right=q&~p&h,
                                  filled_both=e&h,filled_changed=e^h,filled_left=e&~h,filled_right=h&~e)
                result = {k:(len(x),x.den.nunique(),x.ticker.nunique()) for k,y in indicators.items()
                          for x in [z[y]]}
            else:
                require(role=="independent","role")
                groups = {name:set() for name in ("left","right","both","bought_left","bought_right",
                              "filled_both","filled_changed","filled_left","filled_right")}
                for r in z.to_dict("records"):
                    key = (r["den"],r["ticker"])
                    p,q = (int(r[a])+2*int(r[b]),int(r["fill_"+a])+2*int(r["fill_"+b]))
                    if p:
                        groups[("","left","right","both")[p]].add(key)
                    if q:
                        groups[("","filled_left","filled_right","filled_both")[q]].add(key)
                    if q in (1,2):
                        groups["filled_changed"].add(key)
                        if q==p:
                            groups["bought_left" if q==1 else "bought_right"].add(key)
                result = {k:(len(g),len({d for d,_ in g}),len({t for _,t in g})) for k,g in groups.items()}
            for group,(n,days,symbols) in sorted(result.items()):
                rows.append(dict(center=a,control=b,part=period,group=group,keys=n,dates=days,
                                 tickers=symbols,mandatory=group in required(b),
                                 status="PASS" if days>=20 and symbols>=5 else "INSUFFICIENT"))
    return rows


def axes_author(cells):
    out = {}
    for part,years in PARTS.items():
        subset = cells.loc[cells.den.dt.year.isin(years)]
        for field in ("X","K"):
            col = subset[field]
            by_year = col.groupby(subset.den.dt.year).agg(math.fsum).reindex(YEARS,fill_value=0.)
            by_name = col.groupby(subset.ticker).agg(math.fsum).reindex(SYMBOLS)
            out[part,field] = [x/17 for x in by_year.tolist()+by_name.tolist()]
    return out


def axes_peer(cells):
    groups = defaultdict(list)
    for row in cells[["den","ticker","X","K"]].itertuples(index=False):
        for name,value in (("X",row.X),("K",row.K)):
            prefix = ("R1" if row.den.year<2019 else "R2",name)
            for dimension in (row.den.year,row.ticker):
                groups[prefix,dimension].append(value)
    return {(r,f):[math.fsum(groups[(r,f),key])/17 for key in [*YEARS,*SYMBOLS]]
            for r in ("R1","R2") for f in ("K","X")}


def family(panels,role,total=None):
    """Each native panel is 17 x financial dates. K already subtracts that part's top campaigns."""
    method = kernel(role)
    require(total is None or type(total) is int and total>=20550,"count")
    require(set(panels)==set(NAMES),"all eight books")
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
                key = f"S6-01:{a}~{b}:{part}:{field}"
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
    require(len(rows)==36,"36 contrasts")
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
