"""Reconstruct the numerical contents of all seven tables in the signed written peer review."""
from decimal import Decimal as D
from aggregate_s606 import HERE,WEIGHT,matching as sub,one,total,signed,screens,require,NAMES,BOTH,CENTERS
from check_totals import CONDITIONAL

PEER="7a3ae5b9fdff5c90a5cd0e297d05c88b9c6d8b28cbe68047823f50c4cc7e147c"


def expected(t):
    outcomes,enters,base,diffs,night,changes,coords=[[] for _ in range(7)]
    for p in "ABC":
        g=one(screens(t),name=p)
        group=[r for r in t["support"] if r["center"] in (p,"E_"+p)]
        n=len(group)
        votes=len(sub(t["tests"],center=p))
        outcomes.append([p,f'{n-g["failed_coverage"]}/{n}',f'{g["positive"]}/{votes}',g["stage"]])
    for p in CENTERS:
        u=one(t["amounts"],path=p,part="R",group="DAY")
        m=sub(t["time"],path=p,session="DAY")
        prompt=one(t["amounts"],path=p,part="R",group="prompt")
        enters.append([p,total(m,"allowed"),total(m,"selected"),total(m,"filled"),D(prompt["buys"]),
                       D(u["unit"]),D(u["unit"])-D(u["paid"]),D(u["hurdle"])-D(u["paid"]),100*D(u["net"])])
    for a,b in CONDITIONAL[:6]:
        x,y=[one(t["C"],i=NAMES.index(p),period="R") for p in (a,b)]
        buys=[D(one(t["S"],i=NAMES.index(p),p=5)["n"]) for p in (a,b)]
        saved=(D(y["fee"])-D(x["fee"]))*WEIGHT
        change=(D(x["net"])-D(y["net"]))*WEIGHT
        base.append([a+"/"+b,*buys,change-saved,saved,change,100*saved/change])
        parts=[]
        for prefix in ("","E_"):
            for part in BOTH:
                r=one(t["matched"],a=prefix+a,control=prefix+b,part=part)
                parts.extend([D(r["weight"]),D(r["D"])])
        diffs.append([a+"/"+b,*parts])
    for p in CENTERS[3:]:
        for part in (*BOTH,"R"):
            x=one(t["evening"],path=p,part=part)
            k=D(one(t["pairs"],a=p,b="REF",part=part)["delta_K"]) if part!="R" else "—"
            net=D(x["net_delta"])
            night.append([p,part,100*D(x["net_day"]),100*D(x["net_night"]),100*(D(x["fee_delta"])+net),
                          100*net,100*D(x["xs_delta"]),k,D(x["add_net"]),D(x["add_xs"])])
        groups=sub(t["replacement"],path=p)
        early=[r for r in groups if r["case"] in ("failed_day","sold_day","held_day")]
        mixed=[r for r in groups if r["case"] in ("chain_gain","chain_loss")]
        changes.append([p,total(sub(groups,case="common"),"n"),total(early,"n"),
                        total(sub(groups,case="chain_loss"),"n"),total(sub(groups,case="chain_gain"),"n"),
                        -100*total(early,"ref"),100*(total(mixed,"net")-total(mixed,"ref")),
                        100*D(x["net_night"])/net])
    for p in ("REF",*CENTERS[3:]):
        z=one(t["scores"],p=p,view="primary")
        coords.append([p,*[D(z[k]) for k in ("sharpe_ew","dohodnost_pct","prosadka_pct",
                                              "dolya_pribylnyh_dnej_pct")]])
    return outcomes,enters,base,diffs,night,changes,coords


def peer(t):
    raw=signed(HERE.parents[1]/"S5"/"peer606"/"RESULT.md",PEER).decode()
    matrices=[]
    in_table=False
    for line in raw.splitlines():
        if line.startswith("|"):
            if not in_table:
                matrices.append([])
            elif not line.startswith("| ---"):
                matrices[-1].append([v.strip() for v in line.strip("|").split("|")])
        in_table=line.startswith("|")
    check=expected(t)
    require(len(matrices)==len(check)==7,"tables")
    numbers=0
    for a,b in zip(matrices,check):
        require(len(a)==len(b),"table size")
        for actual,want in zip(a,b):
            require(len(actual)==len(want),"width")
            for new,value in zip(actual,want):
                if type(value) is str:
                    require(new==value,"label")
                else:
                    v=D(new.replace("−","-").replace(",","."))
                    require(v.is_finite() and v.as_tuple().exponent in (0,-4),"scale")
                    require(v==value if v.as_tuple().exponent==0 else abs(v-value)<=D(".00005"),"rounding "+new)
                    numbers+=1
    return len(check),sum(map(len,check)),numbers
