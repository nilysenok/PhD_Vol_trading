"""S6-05. Registered coverage and 76 joint monetary contrasts."""
import math
import numpy as np
import pandas as pd
from source_s605 import NAMES,SYMBOLS,YEARS,START,require
from screen01 import PARTS,kernel,axes_author,axes_peer,valid_key
from parts01 import reconcile

from matched_s605 import match,MATCHES
PAIRS=tuple((a,b) for a,q in zip("ABC",("AU AD AJ AF ALL REF","BU BJ BF ALL REF","CM CX CY CF CG CS ALL REF"))
            for b in q.split())
EXTRA=(("AJ","AU"),("AJ","AD"),("BF","BU"),("BF","BJ"),("CF","CM"),("CF","CX"),("CF","CY"),
       ("CG","CF"),("CS","CF"))
DIRECT={"REF"}
GROUPS = ("both","left","right","bought_inside","bought_left","bought_right","filled_both",
          "filled_left","filled_right","blocked_left","blocked_right","incomplete","flat",
          "ready_right","changed_left","changed_right")


def mandatory(a,b):
    if (a,b) not in PAIRS:
        return set()
    if b in DIRECT:
        return {"left","right","bought_left","bought_right"}
    return {"both","right","bought_inside","bought_right"}


def checked(f):
    valid_key(f)
    require(f.state.isin(["READY","FLAT","NOT_READY"]).all() and f.ALL.equals(f.state=="READY")
            and (f.den.dt.dayofweek<5).all(),"source")
    for p in NAMES:
        e = f["fill_"+p]
        s = f["select_"+p]
        require(f[p].dtype==e.dtype==s.dtype==bool and not (s&~f[p]).any() and not (e&~s).any(),"order")
    for a,b in PAIRS+EXTRA:
        if b not in DIRECT:
            require(not (f[a]&~f[b]).any(),"nesting "+a+"/"+b)


def grouped(z,a,b):
    p,q = z[a],z[b]
    x,y = z["fill_"+a],z["fill_"+b]
    s,t = z["select_"+a],z["select_"+b]
    groups = dict(both=p&q,left=p&~q,right=q&~p,bought_inside=p&q&x,bought_left=p&~q&x,
                  bought_right=q&~p&y,filled_both=x&y,filled_left=x&~y,filled_right=y&~x,
                  blocked_left=p&~s,blocked_right=q&~t,incomplete=q&(z.state=="NOT_READY"),
                  flat=q&(z.state=="FLAT"),ready_right=q&~p&z.ALL,changed_left=p&q&x&~y,
                  changed_right=p&q&y&~x)
    return {key:(len(g),g.den.nunique(),g.ticker.nunique()) for key,x in groups.items() for g in [z[x]]}


def by_record(records,a,b):
    result = {k:set() for k in GROUPS}
    for r in records:
        key = r["den"],r["ticker"]
        permit = int(r[a])+int(r[b])*2
        paid = int(r["fill_"+a])+int(r["fill_"+b])*2
        if permit:
            result[("","left","right","both")[permit]].add(key)
        if paid:
            result[("","filled_left","filled_right","filled_both")[paid]].add(key)
        if permit==3:
            if paid in (1,3):
                result["bought_inside"].add(key)
            if paid in (1,2):
                result["changed_left" if paid==1 else "changed_right"].add(key)
        if permit==paid and permit in (1,2):
            result["bought_left" if paid==1 else "bought_right"].add(key)
        if r[a] and not r["select_"+a]:
            result["blocked_left"].add(key)
        if r[b]:
            if not r["select_"+b]:
                result["blocked_right"].add(key)
            if r["state"]!="READY":
                result["incomplete" if r["state"]=="NOT_READY" else "flat"].add(key)
            elif not r[a]:
                result["ready_right"].add(key)
    return {k:(len(v),len({d for d,_ in v}),len({s for _,s in v})) for k,v in result.items()}


def support(f,role):
    checked(f)
    require(role in ("author","independent"),"role")
    output = []
    for part,years in PARTS.items():
        z = f.loc[f.den.dt.year.isin(years)]
        records = z.to_dict("records") if role=="independent" else []
        for a,b in PAIRS+EXTRA:
            counts = grouped(z,a,b) if role=="author" else by_record(records,a,b)
            for k in GROUPS:
                n,d,s = counts[k]
                output.append(dict(center=a,control=b,part=part,group=k,keys=n,dates=d,tickers=s,
                                mandatory=k in mandatory(a,b),status="PASS" if d>=20 and s>=5 else "INSUFFICIENT"))
        for a in "ABC":
            for col in (a,"fill_"+a):
                for code,suffix in ((-2,"minus"),(2,"plus")):
                    group=("buy_" if col!=a else "right_")+suffix
                    if role=="author":
                        part_set=z[z[col]&(z["side_"+a]==code)]
                        n,d,s=len(part_set),part_set.den.nunique(),part_set.ticker.nunique()
                    else:
                        pair={(r["den"],r["ticker"]) for r in records if r[col] and r["side_"+a]==code}
                        n,d,s=len(pair),len({x for x,y in pair}),len({y for x,y in pair})
                    output.append(dict(center=a,control="orientation",part=part,group=group,keys=n,dates=d,
                                       tickers=s,mandatory=True,status="PASS" if d>=20 and s>=5 else "INSUFFICIENT"))
    return output


def matched_support(stats):
    for a,b in MATCHES:
        for part in PARTS:
            for side in ("left","right"):
                rec=stats[a+"_"+b+"_"+part]["all"][side]
                yield dict(center=a,control=b,part=part,group="D_"+side,keys=rec["buys"],dates=rec["dates"],
                           tickers=rec["papers"],mandatory=a!="CG",status="PASS" if rec["enough"] else "INSUFFICIENT")



def rights(paths):
    f = paths["ALL"]["opportunities"].copy()
    require(f.source_id.is_unique,"source identifier")
    keys = pd.MultiIndex.from_frame(f[["ticker","den"]])
    for p,item in paths.items():
        e = item["events"].copy()
        e = e[pd.to_datetime(e.signal_date)>=START]
        d = item["decisions"]
        d = d[pd.to_datetime(d.decision_time)>=START]
        o = item["orders"]
        require(e.source_id.is_unique and d.source_id.is_unique and o.source_id.is_unique and
                set(e.source_id)==set(d.source_id) and set(o.source_id)==set(d.loc[d.selected,"source_id"]),
                "decisions and orders")
        require(o.status.isin(["filled","div","expired","pending"]).all(),"order status")
        source = e.set_index(["ticker","signal_date"]).source_id
        require(source.index.is_unique and source.index.isin(keys).all(),"raw signals outside calendar")
        mapped = source.reindex(keys).reset_index(drop=True)
        if p=="REF":
            f["REF"] = mapped.notna()
            f["ref_id"] = mapped.fillna("")
        else:
            require(item["opportunities"].equals(paths["ALL"]["opportunities"]) and
                    item["prefix"].equals(paths["ALL"]["prefix"]) and mapped.notna().equals(f[p])
                    and mapped[f[p]].equals(f.loc[f[p],"source_id"]),"right attribution "+p)
        bought = set(o.loc[o.status=="filled","source_id"])
        f["fill_"+p] = mapped.isin(bought)
        f["select_"+p] = mapped.isin(o.source_id)
        require(len(bought)==len(item["trades"])==int(f["fill_"+p].sum()),"purchases")
    return f


def analyze(books,role,total=None):
    paths = {p:books[p]["primary"]["tables"] for p in NAMES}
    f = rights(paths)
    groups=support(f,role)
    panels,ranks = {},[]
    for p,item in paths.items():
        panels[p],rank = reconcile(item,role)
        ranks.append(rank.assign(path=p))
    ranked=pd.concat([x for x in ranks if len(x)] or ranks[:1],ignore_index=True)
    stats=family(panels,role,total)
    stats["match"]=match(f,ranked,role)
    groups.extend(matched_support(stats["match"]))
    from duration_s605 import calendar
    holds=calendar(paths,role)
    stats["long"]={p:int(holds.loc[holds.path==p,"over6"].sum()) for p in paths}
    return dict(holds=holds,rights=f,support=pd.DataFrame(groups),ranks=ranked,
                panels=pd.concat([x.assign(path=p) for p,x in panels.items()],ignore_index=True)),stats


def family(panels,role,total=None):
    """Each native panel is 17 x financial dates. K already subtracts that part's top campaigns."""
    method = kernel(role)
    require(total is None or type(total) is int and total>=20836,"count")
    require(set(panels)==set(NAMES),"all eighteen books")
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
    absolute={}
    for a in "ABC":
        z=panels[a]
        for part,years in PARTS.items():
            for field in ("X","net"):
                target=z.loc[z.den.dt.year.isin(years),field]
                net=math.fsum(target) if role=="author" else math.fsum(reversed(target.to_list()))
                absolute[a+":"+part+":"+field]=100*net/17
    rows = {}
    for a,b in PAIRS:
        for part in PARTS:
            for field in ("X","K"):
                key = f"S6-05:{a}~{b}:{part}:{field}"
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
                row["active"]=[i for i,y in enumerate(YEARS) if y in PARTS[part]]
                row["inert"]=[i for i in range(7) if i not in row["active"]]
                require(not set(row["inert"]).intersection(row["Y"]["changes"]),"inactive omission")
                require(abs(row["Y"]["total"]-row["P"]["total"])<=2e-12,"inconsistent axes")
                row["lhs"] = math.fsum(u[:7])*100
                row["rhs"] = math.fsum(v[:7])*100
                row["pp"] = row["Y"]["total"]*100
                require(abs(row["lhs"]-row["rhs"]-row["pp"])<=2e-10,"contrast sum")
                row["money"] = "PASS" if row["pp"]>0 else "REJECT"
                rows[key]=row
    require(len(rows)==76,"76 contrasts")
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
    return dict(rows=rows,grids=grids,N=total,absolute=absolute)
