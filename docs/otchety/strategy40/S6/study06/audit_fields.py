"""Rebuild market release identities by part, avoiding any per-trade or bar input."""
from aggregate_s606 import D,one,matching as sub,total,require,integer,BOTH,NAMES,CENTERS
from check_totals import CONDITIONAL

FIELDS="gn gi b dv fee rf net xs".split()


def units(x,same):
    purchases,sides=integer(x["buys"]),integer(x["sides"])
    require(sides==purchases+integer(x["closed"],0,purchases),"sides")
    fee,rf,net,xs=(D(x[k])*17 for k in ("fee","rf","net","xs"))
    gross=net+fee
    same(gross,sum(17*D(x[k]) for k in FIELDS[:4]))
    same(net-rf,xs)
    same(fee,D("0.0005")*sides)
    for k,n,v in (("unit",purchases,gross),("paid",purchases,fee),
                  ("hurdle",purchases,fee+rf),("breakeven",sides,gross-rf)):
        if n:
            same(D(x[k])*n/10000,v)
        else:
            require(not x[k],"empty denominator")
    for bp in (1,5):
        same(17*D(x["stress"+str(bp)]),xs-D(bp*sides)/10000)


def verify_prices(t,a,p,same):
    sales=sub(t["sales"],path=a,part=p)
    day=one(t["amounts"],path=a,part=p,group="DAY")
    n=integer(day["buys"])
    require(total(sales,"buys")==n,"sales by time")
    for k in FIELDS:
        same(total(sales,k),day[k])
    for event in sales:
        same(D(event["hold"])+D(event["delay"])+17*D(event["dv"]),
             17*(D(event["net"])+D(event["fee"])))
    stages=sub(t["funnel"],path=a,part=p)
    for key in ("n","dates","papers"):
        v=[integer(r[key]) for r in stages]
        require(v==sorted(v,reverse=True),"non-nested funnel")
    z=sub(t["price"],path=a,part=p)
    def leg(key):
        row=one(z,leg=key)
        observed=integer(row["n"],0,n)
        integer(row["positive"],0,observed)
        require(bool(row["sum"])==bool(observed),"missing price path")
        return D(row["sum"] or 0)
    prior=leg("before_open")+leg("open_gap")
    move=leg("first")+leg("last")
    wait=leg("waiting")+leg("entry_gap")
    same(prior+move,leg("decision_P"))
    for name in ("L","U","H","F","P","W8"):
        same(leg("decision_"+name)+wait,leg("entry_"+name))
    if a in ("C","E_C"):
        same(move,sum(leg(k) for k in ("o_g","g_u","u_k","k_r","r_last")))
    flow=sub(t["time"],path=a,part=p,session="DAY")
    same(wait,total(flow,"paid_wait"))


def nights(t,a,p,same):
    z=sub(t["replacement"],path=a,part=p)
    before=one(t["amounts"],path="REF",part=p,group="NIGHT")
    new=one(t["amounts"],path=a,part=p,group="NIGHT")
    lost={"failed_day","sold_day","held_day","chain_loss"}
    require(all(r["case"] in lost|{"common","chain_gain","no_trade","order_only"} for r in z),"case")
    for names,r,k in [(lost|{"common"},before,"ref"),({"common","chain_gain"},new,"net")]:
        fills=[x for x in z if x["case"] in names]
        require(all(not D(x[k]) for x in z if x["case"] not in names),"money without evening entry")
        require(total(fills,"n")==D(r["buys"]),"night purchases")
        same(total(fills,k),r["net"])
    morning=sub(t["morning"],left=a,right=a[2:],part=p)
    for name,side,flag in ((a,"left","a"),(a[2:],"right","b")):
        row=one(t["amounts"],path=name,part=p,group="DAY")
        filled=[x for x in morning if x["fill_"+flag]=="True"]
        require(total(filled,"n")==D(row["buys"]),"morning purchases")
        same(total(filled,"net_"+side),row["net"])


def weights(t):
    for a,b in CONDITIONAL:
        for p in BOTH:
            key=dict(a=a,control=b,part=p)
            z=sub(t["strata"],**key)
            maps=[]
            for side in ("left","right"):
                cells={(r["ticker"],r["band"]):r for r in z if r["side"]==side}
                rows=sub(t["means"],side=side,**key)
                require(len(cells)==len(sub(z,side=side)),"duplicate stratum")
                kept=one(rows,stage="kept")
                weighted=one(rows,stage="weighted")
                for k in ("buys","dates","papers"):
                    require(kept[k]==weighted[k],"unchanged matched sample")
                require(total([r for r in cells.values() if integer(r["weight"])],"n")==D(kept["buys"]),
                        "retained purchases")
                maps.append(cells)
            for cell in set(maps[0])|set(maps[1]):
                n=min(integer(side[cell]["n"],1) if cell in side else 0 for side in maps)
                require(all(integer(x[cell]["weight"])==n for x in maps if cell in x),"weight")
            if b in ("BZ","E_BZ"):
                require(all(not integer(r["buys"]) for r in sub(t["boundaries"],side="right",tag="j8",**key)),
                        "forced B at 8")


def extra(t):
    errors=[]
    def same(a,b):
        err=abs(D(a)-D(b))
        require(err<=D("2e-10"),f"sum mismatch {a} versus {b}")
        errors.append(err)
    require(all(integer(r["N"])==21030 for r in t["masks"]),"search count")
    for x in [*t["amounts"],*t["sales"]]:
        units(x,same)
    weights(t)
    for a in NAMES[1:]:
        for p in BOTH:
            verify_prices(t,a,p,same)
            if a.startswith("E_"):
                nights(t,a,p,same)
    return len(errors),max(errors)
