"""Integrity checks on approved published aggregates supplied in memory. No market source."""
from decimal import Decimal as D
from itertools import combinations
from peer6_totals_s607 import (NAMES,PAIRS,EXTRA,BOTH,integer,matching,total,one,Index,require,
                               inventory,compare_paths,corrections,gates)
from peer6_axes_s607 import conditional,bridges
from r6_funding_s607 import PARTS,ledger
from r6_filter_s607 import verify as filters


class Bounds:
    def __init__(self):
        self.n=0
        self.highest=D()
    def __call__(self,a,b,factor=1):
        gap=abs(D(a)-D(b))/factor
        require(gap.is_finite() and gap<=D("2e-12"),f"amount {a} versus {b} in scale {factor}")
        self.n+=1
        self.highest=max(self.highest,gap)


def family(data,count,same):
    """Check all actual penalties before an independent comparison on the unpenalized grid."""
    require(type(count) is int and count>0,"observed attempts")
    core=[]
    for r in data["masks"]:
        size=integer(r["L"])
        k=integer(r["n"],1,size)
        require(r["N"] and r["corrected"] and integer(r["N"])==count and integer(r["corrected"])==min(size,count*k),"correction")
        require(integer(r["holm"])==size,"Holm resolution")
        core.append(dict(r,N="",corrected=""))
    require(len(core)==14400 and sum(r["active"]=="False" for r in data["omissions"])==350,"mask scope")
    corrections(dict(data,masks=core),same)


def bounds(group,left,right,same):
    n,k=integer(group["n"]),integer(group["k"])
    b=integer(group["b"],0,integer(group["fixed"]))
    status=group["status"]
    require(status in ("new_entry","night_or_carry_changed","queue_changed","funding_changed",
                       "posting_changed","conditional"),"unknown ceiling status")
    flags={name:integer(group[name]) for name in
           ("added","lost","posting_changed","cost_changed","slot_changed","night_changed")}
    require(bool(flags["added"])==(status=="new_entry"),"additional positions")
    if status=="queue_changed":
        require(flags["slot_changed"]+flags["night_changed"]>0,"queue indication")
    if status=="funding_changed":
        require(flags["cost_changed"]>0,"funding indication")
    if status=="conditional":
        require(not any(flags[c] for c in flags if c!="lost") and k<=n,"fixed contributions")
        require(integer(left["buys"])==k+b and integer(right["buys"])==n+b,"joint ranking base")
        for book,size in ((left,k+b),(right,n+b)):
            require(integer(book["h5"])==min(size,max(1,round(size*.05))),"joint h")
        require(integer(group["fixed"])==integer(right["carry"])+b,"carry counted once")
    for metric in ("net","move","xs","K5"):
        val=group["upper_"+metric]
        if status=="conditional":
            require(D(val).is_finite() and D(val)+D("2e-12")>=D(left[metric]),"below selected")
            if n==k:
                same(val,left[metric])
        else:
            require(val=="","ceiling without a fixed list")


def hurdle(row,same):
    n=integer(row["buys"])
    m=integer(row["sides"],n,2*n)
    needed=D(row["paid"])+D(row["funding"])-D(row["carried"])-D(row["night"])
    if n:
        same(D(row["target"])*n/170000,needed)
        same(D(row["unit"])*n/170000,needed+D(row["balance"]))
        same(D(row["breakeven"])*m/170000,D(row["balance"])+D(row["paid"]))
    else:
        same(needed,-D(row["balance"]))
        same(row["funding"],0)


def compare(data,same):
    for x in data["threshold"]:
        hurdle(x,same)
    for a,b in PAIRS+EXTRA:
        for part in PARTS:
            left,right=[one(data["ranked"],path=p,part=part) for p in (a,b)]
            row=one(data["lists"],a=a,control=b,part=part)
            bounds(row,left,right,same)
            if part!="R":
                x=one(data["pairs"],a=a,b=b,part=part)
                for k,metric in (("X","xs"),("net","net"),("K","K5")):
                    same(D(x["delta_"+k])/100,D(left[metric])-D(right[metric]))
            if row["skips_only"]=="True":
                r=one(data["effects"],a=a,control=b,part=part,metric="net")
                same(r["added"],0)
                same(r["common"],0)
                same(r["delta"],-D(r["lost"]))
            else:
                require(row["skips_only"]=="False","fixed-list flag")
    for name in NAMES[13:]:
        for part in PARTS:
            delta=one(data["entry_bridge"],path=name,part=part)
            classes=matching(data["substitution"],path=name,part=part)
            changes=one(data["evening"],path=name,part=part)
            shift=one(data["threshold"],path=name,part=part)
            same(changes["xs_night"],shift["night"])
            for item in classes:
                enough=integer(item["dates"])>=20 and integer(item["tickers"])>=5
                require(item["supported"]==str(enough),"replacement strength")
                if item["group"]=="failed_day":
                    require(integer(item["buys"])==0,"unfilled purchase")
                    for k in ("net","xs","fee","rf"):
                        same(item[k+"_day"],0)
            if part!="R":
                swaps=matching(data["replacement"],path=name,part=part)
                for item in classes:
                    key=item["group"]
                    if key=="other_day":
                        continue
                    records=matching(swaps,case=key)
                    require(total(records,"n")==D(item["n"]),"night classification")
                    same(total(records,"net"),item["net_night"])
                    same(total(records,"ref"),item["net_old"])
            if delta["status"]=="conditional":
                require(not integer(delta["common_changed"]) and not integer(delta["common_rf_changed"]),
                        "assignment changed on same buys")
                require(not any(integer(one(data["reservation"],path=p,part="R")["negative"])
                                for p in (name,"REF")),"uncommitted evening reserve")
                require(all(not integer(z["n"]) for z in classes if z["group"] in ("chain_gain","chain_loss")),
                        "displacement beyond current slot")
                require(D(delta["fixed_X"])+D("2e-12")>=max(D(),D(delta["xs_entry"])),"X bound")
    for i,j in combinations(range(25),2):
        for part in PARTS:
            a=one(data["joint"],i=i,j=j,part=part)
            require(D(a["loss_i"])<=0 and D(a["loss_j"])<=0,"joint drawdowns")
            d=D(a["deepest_both"])
            require(max(D(a["loss_i"]),D(a["loss_j"]))<=d<=0 and (d<0)==bool(integer(a["joint"])),
                    "joint drawdown extrema")


def timeline(data,same):
    for name in NAMES:
        slots=["NIGHT"] if name=="REF" else ["DAY","NIGHT"] if name.startswith("E_") else ["DAY"]
        for t in BOTH:
            for session in slots:
                fields=dict(path=name,session=session,part=t)
                detailed=matching(data["execution"],**fields)
                for label,col in (("state","state"),("time","own")):
                    groups=matching(data[label],**fields)
                    require({r[col] for r in groups}=={r[col] for r in detailed} and
                            len(groups)==len({r[col] for r in groups}),"flow keys")
                    for r in groups:
                        rows=matching(detailed,**{col:r[col]})
                        for k in ("n","allowed","selected","filled","unclosed","late","changed","zero_v","same_open",
                                  "wait_n","paid_wait_n","wait","paid_wait","gap","exit_gap"):
                            same(total(rows,k),r[k])
                require(total(detailed,"n")==dict(R1=17731,R2=13311)[t],"period weekdays")
                item=one(data["amounts"],path=name,part=t,group=session)
                require(total(detailed,"filled")==D(item["buys"]),"fill counts")
                if session=="DAY":
                    s=matching(data["funnel"],path=name,part=t)
                    for stage,k in (("all","n"),("right","allowed"),("submitted","selected"),("buy","filled")):
                        require(D(one(s,stage=stage)["n"])==total(detailed,k),"funnel")
    require(total(data["time"],"n")==37*31042,"all sessions")


def validate(rows,count):
    from verify_samples import ALL,SIZES
    require(set(rows)==ALL and all(len(rows[k])==n for k,n in SIZES.items()),"complete summary set")
    data={name:Index(group) for name,group in rows.items()}
    cost=Bounds()
    inventory(data)
    detail=ledger(data,cost)
    timeline(data,cost)
    filters(data,cost)
    rounded=compare_paths(data,cost)
    conditional(data,lambda a,b:cost(a,b,10000))
    bridges(data,cost)
    gates(data)
    compare(data,cost)
    family(data,count,cost)
    return dict(checks=cost.n,worst=str(cost.highest),rounded=rounded,
                requests={p:detail[p,"R"] for p in NAMES})
