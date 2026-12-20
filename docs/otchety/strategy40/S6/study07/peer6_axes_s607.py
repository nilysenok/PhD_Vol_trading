"""Accounting and exact D identities on S6-07 aggregate rows alone."""
from fractions import Fraction as Q
from peer6_totals_s607 import (D,require,integer,matching,one,total,CONDITIONAL,TICKERS,
                                NAMES,PAIRS,EXTRA,BOTH,sign)
MEASURES=("original","fresh","exact")
OUTCOMES=("net","move")
CASH="gn gi b dv fee rf net xs gross move".split()


def point(r):
    mass=integer(r["weight"])
    sides={}
    signs=[]
    for field in MEASURES:
        def col(key):
            return r[field+key]
        pair=tuple(Q(col("_"+side)) for side in ("left","right"))
        require(all(str(v)==col("_"+s) for v,s in zip(pair,("left","right"))),"fraction format")
        sides[field]=pair
        integer(col("_positive_mass"),0,mass)
        if not mass:
            require(pair==(0,0) and all(col(k)=="" for k in ("","_sign","_upper","_m1","_m2")),"no estimate")
            continue
        x,y=(10000*v/mass for v in pair)
        signs.append(sign(x-y))
        require(integer(col("_sign"),-1,1)==signs[-1],"exact direction")
        require(all(float(v)==float(col(k)) for v,k in ((x,"_m1"),(y,"_m2"),(x-y,""))),"exact side")
        require(float(col("_upper"))>=max(0.,float(x-y)) and D(col("_upper")).is_finite(),"fixed cell bound")
    require(r["stable"]==(str(len(set(signs))==1) if mass else ""),"accumulation")
    return sides


def removals(rows,years):
    by={r["omission"]:r for r in rows}
    require(len(by)==len(rows) and set(by)=={"all",*TICKERS,*map(str,years)},"removal set")
    full=by["all"]
    m=integer(full["weight"])
    require(total([by[t] for t in TICKERS],"weight")==16*m,"ticker weight")
    require(total([by[str(y)] for y in years],"weight")<=(len(years)-1)*m,"year bound")
    proof={}
    for k,r in by.items():
        integer(r["weight"],0,m)
        proof[k]=point(r)
    for method in MEASURES:
        for i in (0,1):
            require(sum(proof[t][method][i] for t in TICKERS)==16*proof["all"][method][i],"weighted sum")
    return by


def conditional(data,same):
    for a,b in CONDITIONAL:
        for part,years in (("R1",range(2015,2019)),("R2",range(2019,2022))):
            kw=dict(a=a,control=b,part=part)
            d=one(data["matched"],**kw)
            m=integer(d["weight"])
            proof={}
            for axis in OUTCOMES:
                block=matching(data["sensitivity"],axis=axis,**kw)
                proof[axis]=removals(block,years)
                row=proof[axis]["all"]
                require(integer(row["weight"])==m,"full mass")
                for k,suffix in (("D",""),("m1","_m1"),("m2","_m2")):
                    require(d[axis+"_"+k]==row["original"+suffix],"same signed outcome")
            for key,r in proof["net"].items():
                other=proof["move"][key]
                for k in ("weight","cells","left_buys","right_buys","left_papers","right_papers","left_dates","right_dates"):
                    require(r[k]==other[k],"outcome composition")
            sides=[]
            cells={}
            for side,p in (("left","m1"),("right","m2")):
                groups=matching(data["means"],side=side,**kw)
                g=one(groups,stage="weighted")
                raw=one(groups,stage="before")
                kept=one(groups,stage="kept")
                strata=matching(data["strata"],side=side,**kw)
                cond=one(data["support"],center=a,control=b,part=part,group="D_"+side)
                require(D(g["mass"])==m==total(strata,"weight") and
                        integer(g["buys"])==integer(row[side+"_buys"])==integer(cond["keys"])==
                        integer(kept["buys"])==integer(kept["mass"]),"weighted support")
                require(total(strata,"n")==D(raw["buys"])==D(raw["mass"]),"raw purchases")
                cells[side]={(z["ticker"],z["band"]):(integer(z["n"],1),integer(z["weight"])) for z in strata}
                require(len(cells[side])==len(strata),"duplicate stratum")
                for axis in OUTCOMES:
                    if m:
                        same(g[axis],d[axis+"_"+p])
                        same(sum(D(z["weight"])*D(z[axis]) for z in strata)/m,g[axis])
                    else:
                        require(g[axis]==d[axis]=="","empty outcome")
                for stage in groups:
                    partition(data,kw,stage,same)
                sides.append(g)
            for cell in set(cells["left"])|set(cells["right"]):
                n=min(s.get(cell,(0,0))[0] for s in cells.values())
                require(all(s.get(cell,(0,0))[1]==n for s in cells.values()),"two-sided weight")
            for t in TICKERS:
                w=sum(c[1] for key,c in cells["left"].items() if key[0]==t)
                require(m-integer(proof["net"][t]["weight"])==w,"omitted ticker")
            if m:
                for k in CASH:
                    same(D(sides[0][k])-D(sides[1][k]),d[k])
                for axis in OUTCOMES:
                    same(d[axis+"_D"],d[axis])


def partition(data,kw,g,same):
    k=dict(**kw,stage=g["stage"],side=g["side"])
    for pair in (("free","blocked"),("same_buy","no_buy")):
        items=[one(data["boundaries"],tag=name,**k) for name in pair]
        require(total(items,"buys")==D(g["buys"]),"tag coverage")
        same(total(items,"mass"),g["mass"])
        for axis in OUTCOMES:
            for r in items:
                require((D(r["mass"])>0)==bool(r[axis])==bool(integer(r["buys"])),"tag availability")
            if D(g["mass"]):
                same(sum(D(x["mass"])*D(x[axis]) for x in items if x[axis])/D(g["mass"]),g[axis])
    fields=matching(data["distribution"],**k)
    require(len(fields)==6 and len({f["field"] for f in fields})==6,"balancing variables")
    for f in fields:
        require(f["mean"]==g[f["field"]],"group mean")
        if f["mean"]:
            require(D(f["q10"])<=D(f["q50"])<=D(f["q90"]),"ordered quantiles")
        else:
            require(all(not f[h] for h in ("q10","q50","q90")),"empty quantiles")


def night(data,p,part,same):
    key=dict(path=p,part=part)
    flow=one(data["entry_bridge"],**key)
    totals=matching(data["substitution"],**key)
    groups={r["group"] for r in totals}
    direct={"sold_day","held_day","failed_day"}
    require(groups==direct|{"common","other_day","chain_loss","chain_gain"} and len(totals)==7,"night groups")
    require(total([r for r in totals if r["group"] in direct],"n")==D(flow["direct"]),"direct replacements")
    require(total(totals,"buys")==D(one(data["amounts"],group="DAY",**key)["buys"]),"day coverage")
    for k in ("gross","net","xs","rf","fee"):
        for r in totals:
            same(D(r[k+"_day"])+D(r[k+"_night"])-D(r[k+"_old"]),r[k])
        same(total(totals,k),flow[k+"_entry"])
        same(D(flow[k+"_financial"])-D(flow[k+"_entry"]),flow[k+"_carry"])
        if part=="R":
            same(flow[k+"_carry"],0)
        if k in ("net","fee","xs"):
            same(flow[k+"_financial"],one(data["evening"],**key)[k+"_delta"])
    require((flow["status"]=="conditional")==bool(flow["fixed_X"]),"availability of ceiling")


def bridges(data,same):
    for part in ("R",*BOTH):
        ranked={p:one(data["ranked"],path=p,part=part) for p in NAMES}
        for p,r in ranked.items():
            kw=dict(path=p,part=part)
            clock=matching(data["clock"],**kw)
            require(total(clock,"n")==D(r["buys"])+D(r["carry"]),"clock coverage")
            same(total(clock,"net"),r["net"])
            for pct in (1,5,10):
                item=one(data["trimmed"],pct=pct,**kw)
                n=integer(r["buys"])
                expected=min(n,max(1,round(n*(pct/100))))
                require(integer(item["buys"])==n and integer(item["removed"])==
                        integer(r["h"+str(pct)])==expected,"number trimmed")
                same(r["K"+str(pct)],item["net"])
            if p=="REF":
                continue
            t=one(data["threshold"],**kw)
            n=integer(t["buys"])
            sides=integer(t["sides"],n,2*n)
            same(t["paid"],D(sides)/2000/17)
            same(t["balance"],D(r["xs"])-(D(ranked["REF"]["xs"]) if p.startswith("E_") else D(0)))
            if n:
                same(D(t["gap"])*n/170000,-D(t["balance"]))
                same(D(t["target"])-D(t["unit"]),t["gap"])
            else:
                require(not any(t[f] for f in ("target","unit","gap","breakeven")),"no purchases")
            for bp in (1,5):
                same(t["stress"+str(bp)],D(t["balance"])-D(bp*sides)/170000)
            if p.startswith("E_"):
                night(data,p,part,same)
        for a,b in PAIRS+EXTRA:
            kw=dict(a=a,control=b,part=part)
            left,right=ranked[a],ranked[b]
            ls=one(data["lists"],**kw)
            size=lambda r:integer(r["buys"])+integer(r["carry"])
            require(size(left)==integer(ls["common"])+integer(ls["added"]) and
                    size(right)==integer(ls["common"])+integer(ls["lost"]),"list coverage")
            for metric in (*CASH,"K1","K5","K10"):
                e=one(data["effects"],metric=metric,**kw)
                same(D(e["added"])-D(e["lost"])+D(e["common"]),e["delta"])
                same(D(left[metric])-D(right[metric]),e["delta"])
            scale=one(data["scaled"],**kw)
            x,y=[D(scale[k]) for k in ("exp_a","exp_b")]
            for k in ("xs","net","K5"):
                if min(x,y):
                    u,v=min(x,y)/x,min(x,y)/y
                    same(scale[k],D(left[k])*u-D(right[k])*v)
                else:
                    require(not scale[k],"zero exposure")
        for r in matching(data["joint"],part=part):
            n=integer(r["dates"],1)
            x,y=[integer(r[k],0,n) for k in ("below_i","below_j")]
            integer(r["joint"],max(0,x+y-n),min(x,y))
