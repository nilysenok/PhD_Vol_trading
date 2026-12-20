"""Recompute conditional support and the decision for each book on each half."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
import math
from published506 import decode,require
from matrix_checks import rows,one,sign,calendar
from cash506 import PARTS,BASE,DEN,allocated,adjustments,portfolios,compare_paths,dominance,recipients

NOMINAL=Q(float(Q(2000,2001)))
NONE="means contrasts prefix within contrast sign fresh exact agreement".split()
LABELS={"A":"A_T A_H A_G","B":"B_Y B_F B_T B_G","C":"C_T C_L C_H C_G"}


class Check:
    def __init__(self):
        self.n=0
        self.maximum=0.

    def __call__(self,a,b):
        err=abs(float(a)-float(b))
        require(math.isfinite(err) and err<2e-12,("sums",a,b))
        self.n+=1
        self.maximum=max(self.maximum,err)


def means(r):
    if not r["weight"]:
        require(all(r[k] is None for k in NONE),"empty sides")
        return [None,None]
    m=[[Q(x) for x in v] for v in decode(r["means"])]
    prefix=decode(r["prefix"])
    within=decode(r["within"])
    require(len(m)==len(prefix)==len(within)==2,"sides")
    for x,p,w in zip(m,prefix,within):
        require(len(x)==3 and x[0]-x[1]==Q(p) and x[1]-x[2]==Q(w),"accumulation")
    delta=[a-b for b,a in zip(*m)]
    record,=decode(r["contrasts"])
    require(delta==[Q(int(n),int(d)) for n,d in record["ratios"]],"exact contrasts")
    signs=[sign(x) for x in delta]
    require(signs==record["signs"]==[r[k] for k in ("sign","fresh","exact")],"exact signs")
    require(r["contrast"]==float(delta[0]) and r["agreement"]==record["agreement"]==(len(set(signs))==1),
            "sign agreement")
    return [v[0] for v in m]


def power(r):
    enough=True
    for i in ("0","1"):
        n,t,u=[r["matched"+i+"_"+k] for k in ("n","dates","tickers")]
        require(0<=r["weight"]<=n<=r["raw"+i+"_n"] and 0<=u<=min(n,17) and
                0<=t<=n and bool(t)==bool(u)==bool(n)==bool(r["weight"]),"matched support")
        enough &= t>=20 and u>=5
    require(r["status"]==("SUPPORTED" if enough else "INSUFFICIENT") and r["sides"]==2,"status")
    return means(r)


def describe(items):
    return dict(count=len(items),supported=sum(i["status"]=="SUPPORTED" for i in items),
                signs=dict(Counter(str(i["sign"]) for i in items)),empty=sum(not i["weight"] for i in items),
                unstable=sum(i["agreement"] is False for i in items))


def shape(x,n,mass,net,near):
    require(x["n"]==n and x["mass"]==mass,"sample size")
    if not mass:
        require(x["net"] is None and all(v==0 for k,v in x.items() if k.endswith("_mass")),"empty shape")
        return
    if x["weighted"]:
        require(net is not None,"weighted target")
        near(Q(x["net"])/NOMINAL,net)
    for k,fields in (("to_six",("first","hour")),("to_twelve",("to_six","wait_break","confirm")),
                     ("before",("gap","pre_open","to_twelve","queue"))):
        if all(x[f] is not None and x[f+"_mass"]==x[k+"_mass"] for f in (k,*fields)):
            near(x[k],math.fsum(x[f] for f in fields))
    if x["signed_gap"] is not None:
        require(x["abs_gap"]>=abs(x["signed_gap"])-2e-12,"gap magnitude")


def conditional(d,near):
    support,omitted=d["support"],d["exclusions"]
    require(len(support)==80 and len(omitted)==1640 and sum(r["required"] for r in support)==44,"coverage")
    require(len({(r["book"],r["part"]) for r in support})==80 and len(d["shapes"])==320,"support keys")
    for row in omitted:
        power(row)
    result=[]
    for r in support:
        avg=power(r)
        keys=dict(book=r["book"],part=r["part"])
        sizes=rows(d["attrition"],**keys)
        tags=rows(d["stages"],**keys)
        require(sum(x["n"] for x in tags if x["cause"]=="SAMPLE")==r["raw0_n"]+r["raw1_n"],"sample")
        cells=defaultdict(lambda:[0,0])
        for x in sizes:
            require(x["total"]==x["common"]+x["excluded"],"attrition")
            cells[x["ticker"],x["early"]][x["side"]]+=x["common"]
        require(sum(map(min,cells.values()))==r["weight"],"common mass")
        detail=[]
        for i in range(2):
            for weighted in (False,True):
                t=one(d["shapes"],side=i,weighted=weighted,**keys)
                n=r[("matched" if weighted else "raw")+str(i)+"_n"]
                shape(t,n,r["weight"] if weighted else n,avg[i],near)
                detail.append({k:t[k] for k in ("n","net","gap","before","holding")})
        group=rows(omitted,**keys)
        labels={str(x["excluded"]) for x in group}
        years=range(2015,2019) if r["part"]=="R1" else range(2019,2022)
        require(labels==set(map(str,years))|{i["ticker"] for i in d["units"]} and
                len(labels)==len(group),"omission inventory")
        result.append(dict(**keys,required=r["required"],weight=r["weight"],status=r["status"],shapes=detail,
            contrasts=[r[k] for k in ("contrast","sign","fresh","exact")],
            counts=[[r[tag+str(i)+"_"+k] for k in ("n","dates","tickers")]
                    for tag in ("raw","matched") for i in (0,1)],removed=describe(group)))
    return result


def verdict(group):
    eligible=[r for r in group if r["status"]=="SUPPORTED"]
    if any(r["sign"]<=0 for r in eligible):
        return "REJECT"
    if len(eligible)!=len(group):
        return "INSUFFICIENT"
    if any(r["agreement"] is False for r in eligible):
        return "UNSTABLE"
    return "POSITIVE"


def cash_ok(x):
    return min(x["net"],x["xs"],x["clean"])>0 and x["k"]>=0


def decisions(d,cash,pairs,near):
    require(len(d["stage"])==12,"stages")
    output=[]
    for p in PARTS:
        for i in ("","E_"):
            for name in BASE:
                a=i+name
                r=one(d["stage"],book=a,part=p)
                group=[one(d["support"],book=i+x,part=p,required=True) for x in LABELS[name].split()]
                unstable={x["label"] for x in group if x["agreement"] is False}
                under={x["label"] for x in group if x["status"]!="SUPPORTED"}
                require(r["eligible"]==len(group) and r["sufficient"]==len(group)-len(under),"sufficiency")
                require(unstable==set(filter(None,r["unstable"].split(","))) and
                        under==set(filter(None,r["underpowered"].split(","))),"unstable or insufficient")
                require(verdict(group)==r["required"],"conditional verdict")
                b=i+BASE[name]
                pair=pairs[a,b,p]
                for k in ("net","gross","x","k","clean"):
                    near(r[k],pair["xs" if k=="x" else k])
                controls=[i+q for q in DEN[name]]+(["E_REF"] if i else [])
                failed={q for q in controls if not cash_ok(pairs[a,q,p])}
                require(set(filter(None,r["failed"].split(",")))==failed and r["money"]==(not failed),"money")
                day=cash[name,p]
                require(r["day"]==(min(day["net"],day["xs"])>0),"day")
                output.append(dict(stage=r,cash=cash[a,p],comparison={q:pairs[a,q,p] for q in controls}))
    return output


def verify(d,mark):
    near=Check()
    masks=adjustments(d,near)
    mark("MASKS",tests=masks)
    dates=calendar(d)
    require(sum(r[0] for r in dates)==31042,"dates")
    contrasts=conditional(d,near)
    mark("CONDITIONS",ready=dates,support=describe(d["support"]),required=describe(rows(d["support"],required=True)),
         removals=describe(d["exclusions"]),items=contrasts,flow=d["funnel"])
    cash=portfolios(d,near)
    pairs=compare_paths(d,cash,near)
    totals={k:v for (k,p),v in cash.items() if p=="R"}
    mark("MONEY",totals=totals,tests=decisions(d,cash,pairs,near),reserve=allocated(d,near),
         controls={"~".join((a,b)):v for (a,b,p),v in pairs.items() if p=="R"})
    mark("DISTRIBUTION",axes=recipients(d,pairs),movements=[x for x in d["path"] if
         x["book"] in {"A","B","C","TA","BY","TC","E_A","E_B","E_C"}])
    graph=dominance(d,near)
    mark("GRAPH",**graph)
    return dict(equalities=near.n,maximum=near.maximum,books=len(totals),pairs=len(pairs),edges=graph["edges"])
