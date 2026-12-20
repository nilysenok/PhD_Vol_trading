"""Cross-check full money, entry cohorts, chronological charges, reserve and family masks."""
from fractions import Fraction as Q
from itertools import product
from math import fsum
from matrix_checks import rows,one,sign
from published506 import N,require

PARTS=("R1","R2")
YEARS=tuple(str(y) for y in range(2015,2022))
DAY="Q TA AH GA A TB BY GB B TC GC C".split()
BOOKS=("REF118","E_REF",*DAY,*("E_"+p for p in DAY))
BASE=dict(A="TA",B="BY",C="TC")
DEN=dict(A=("Q","TA","AH","GA"),B=("Q","TB","BY","GB"),C=("Q","TC","GC"))


def adjustments(d,near):
    results={}
    years={(r["book"],r["label"]):r for r in rows(d["slices"],group="year")}
    days=[years["A",y]["dates"] for y in YEARS]
    require(sum(days)==1765 and min(days)>0 and all([years[b,y]["dates"] for y in YEARS]==days for b in BOOKS),
            "financial dates")
    changes=[[round(10**12*(years[a,y]["net"]-years[b,y]["net"])) for y in YEARS] for a,b in BASE.items()]
    require(len(d["adjustment"])==len(d["maxT"])==6,"masks")
    for n in (7,4):
        cases=[]
        for bits in product((1,-1),repeat=n):
            signs=bits if n==7 else tuple(bits[i//2] for i in range(7))
            vals=[[x*y for x,y in zip(arr,signs)] for arr in changes]
            cases.append([min(Q(sum(u[:4]),sum(days[:4])),Q(sum(u[4:]),sum(days[4:]))) for u in vals])
        raw=[sum(t[i]>=value for t in cases) for i,value in enumerate(cases[0])]
        holm=[0]*3
        step=0
        for j,i in enumerate(sorted(range(3),key=raw.__getitem__)):
            step=max(step,min(len(cases),(3-j)*raw[i]))
            holm[i]=step/len(cases)
        for i,k in enumerate(BASE):
            r=one(d["adjustment"],book=k,masks=len(cases))
            s=one(d["maxT"],book=k,masks=len(cases))
            high=sum(max(t)>=cases[0][i] for t in cases)
            for x in (r,s):
                require(x["n"]==raw[i] and x["nmax"]==high,"tails")
                near(x["observed"],cases[0][i]/10**12)
                near(x["holm"],holm[i])
            near(r["raw"],raw[i]/len(cases))
            near(r["maxT"],high/len(cases))
            search(r)
            results[k+str(n)]=[raw[i],high,holm[i],r["observed"],r["search"],r["binary"]]
    return results


def search(r):
    n,m,b=r["n"],r["masks"],r["binary"]
    require(r["N"]==N and m in (128,16) and type(n)==int and 1<=n<=m and
            r["search"]==min(1,N*n/m) and type(b)==int and 1<=b<=64 and 2**(b-1)<20*N<=2**b,"search")


def allocated(d,near):
    out={}
    for s in d["reserve"]:
        require(0<=s["strict"]<=s["wanted"]<=s["accepted"]<=s["n"] and
                0<=s["denied"]<=s["reserve_denied"]<=s["accepted"] and
                s["strict"]+s["denied"]==s["wanted"],"payment")
    for a in BOOKS:
        blocks=rows(d["reserve"],book=a)
        out[a]={k:sum(r[k] for r in blocks)
                for k in ("n","accepted","wanted","strict","denied","reserve_denied","need_full")}
        if blocks:
            near(out[a]["wanted"],one(d["scores"],book=a)["trades"])
    return out


def portfolios(d,near):
    cols="net fee rf xs gn gi dv b u buy sell".split()
    yr=d["ticker_year"]
    require(len(yr)==len({(r["book"],r["t"],str(r["year"])) for r in yr})==26*17*7,"year ticker")
    names={r["t"] for r in yr}
    require(len(names)==17 and {str(r["year"]) for r in yr}==set(YEARS) and
            {r["book"] for r in yr}==set(BOOKS),"inventory")
    for r in yr:
        near(r["gn"]+r["gi"]+r["b"]+r["dv"],r["net"]+r["fee"])
        near(r["net"]-r["rf"],r["xs"])
        near(r["fee"],r["u"]*.0005)
    result={}
    for a in BOOKS:
        totals=one(d["slices"],book=a,group="total",label="R")
        near(one(d["scores"],book=a)["trades"],totals["buy"])
        near((totals["buy"]+totals["sell"])/2001/17,totals["fee"])
        near(one(d["trades"],book=a,group="all")["sum_net"],totals["net"])
        for g in ("t","year","month","quarter","part","regime","vol","liq","losses"):
            sections=rows(d["slices"],book=a,group=g)
            for k in cols:
                near(fsum(r[k] for r in sections),totals[k])
        for table in ("hours","season","components"):
            near(fsum(r["net"] for r in rows(d[table],book=a)),totals["net"])
        for part in (*PARTS,"R"):
            y=[r for r in yr if r["book"]==a and (part=="R" or (int(r["year"])<2019)==(part=="R1"))]
            v=totals if part=="R" else one(d["slices"],book=a,group="part",label=part)
            cash={k:fsum(r[k] for r in y) for k in cols}
            for k in cols:
                near(cash[k],v[k])
            clock=[one(d["clock"],book=a,part=p) for p in PARTS if p==part or part=="R"]
            for src,dst in (("x","xs"),("funding","rf"),("fee","fee"),("n","buy"),("net","net")):
                near(fsum(r[src] for r in clock),v[dst])
            cash.update({k:fsum(r[k] for r in clock) for k in ("entry_net","clean","k","reduced")})
            cash["gross"]=cash["net"]+cash["fee"]
            if part=="R":
                near(cash["k"],cash["reduced"])
                near(cash["net"],cash["entry_net"])
                for t in rows(d["tail"],book=a):
                    near(t["removed"]+t["left"],v["net"])
                    if t["top"]==5:
                        near(t["left"],cash["k"])
            else:
                legs=rows(d["components"],book=a,part=part)
                near(fsum(r["net"] for r in legs),cash["entry_net"])
                day=rows(d["path"],book=a,part=part)
                daily=fsum(x["net_sum"] for x in day)/17
                night=fsum(x["net"] for x in legs if x["kind"]=="NIGHT")
                if a in DAY or a.startswith("E_"):
                    near(daily+night,cash["entry_net"])
                cash.update(day=daily,night=night)
            result[a,part]=cash
    return result


def compare_paths(d,cash,near):
    pairs={}
    for r in d["differences"]:
        a,b,p=r["a"],r["b"],r["part"]
        x,y=cash[a,p],cash[b,p]
        fields="net xs fee rf gn gi dv u k reduced entry_net clean gross".split()
        for k in fields:
            near(r[k],x[k]-y[k])
        near(r["gross"],r["gn"]+r["gi"]+r["dv"]+x["b"]-y["b"])
        near(r["net"],r["gross"]-r["fee"])
        near(r["transfer"],r["k"]-r["reduced"])
        if p!="R":
            moved=rows(d["moves"],a=a,b=b,part=p)
            near(fsum(v["net"] for v in moved),r["entry_net"])
        pairs[a,b,p]={k:r[k] for k in fields}
    require(len(pairs)==len(d["differences"]) and len(pairs)==62*3,"pair coverage")
    for r in d["path"]:
        for k in ("holding","confirm","queue","gap","before","net"):
            require(0<=r[k+"_n"]<=r["n"] and (r[k+"_sum"] is None)==(r[k+"_n"]==0),"path count")
        sums=[r[k+"_sum"] for k in ("gap","pre_open","first","hour","wait_break","confirm","queue")]
        if r["before_n"]==r["n"]:
            near(r["before_sum"],fsum(sums))
    return pairs


def recipients(d,pairs):
    out={}
    for p in ("R1","R2","R"):
        for a,b in [(k,v) for k,v in BASE.items()]+[("E_"+k,"E_REF") for k in BASE]:
            x,y=[{(int(r["year"]),r["t"]):r for r in d["ticker_year"] if r["book"]==k and
                  (p=="R" or (int(r["year"])<2019)==(p=="R1"))} for k in (a,b)]
            diffs={}
            for name in ("net","xs","fee","rf"):
                v={k:x[k][name]-y[k][name] for k in x}
                all_sum=fsum(v.values())
                require(abs(all_sum-pairs[a,b,p][name])<2e-12,"recipient sums")
                axes=[]
                for i in (0,1):
                    buckets=[fsum(v[k] for k in v if k[i]==t) for t in sorted({k[i] for k in v})]
                    axes.append(dict(above=sum(w>0 for w in buckets),negative=sum(w<0 for w in buckets),
                              min=min(buckets),max=max(buckets),sum=all_sum))
                diffs[name]=axes
            out["/".join((a,b,p))]=diffs
    return out


def dominance(d,near):
    scores={r["book"]:r for r in d["scores"]}
    require(len(d["scores"])==26 and set(scores)==set(BOOKS),"books")
    expected={(a,b) for a,x in scores.items() for b,y in scores.items()
              if a!=b and x["family"] and x["family"]==y["family"]}
    edges=set()
    for r in d["fronts"]:
        a,b=r["a"],r["b"]
        expected.remove((a,b))
        signs=[]
        for f in ("sh","annual","dd","days"):
            delta=Q(scores[b][f])-Q(scores[a][f])
            sides=[Q(r[role+"_"+f]) for role in ("author","independent")]
            require(all(sign(x)==r["sign_"+f] for x in [delta,*sides]), "coordinate")
            signs.append(sign(delta))
        edge=min(signs)>=0 and max(signs)>0
        require(r["edge"]==edge,"edge")
        if edge:
            edges.add((a,b))
    require(not expected and len(d["fronts"])==288,"graph")
    front=[]
    for a,v in scores.items():
        if v["family"]:
            above={b for u,b in edges if u==a}
            require(above==set(filter(None,v["superior"].split(","))),"dominated")
            if not above:
                front.append(a)
    return dict(front=front,edges=len(edges),scores={k:scores[k] for k in ("A","B","C","E_A","E_B","E_C","E_REF")})
