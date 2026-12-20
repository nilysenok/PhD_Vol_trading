"""Validate accounting and decisions independently on S5's one synthetic fixture."""
from itertools import product
from fractions import Fraction as Q
import math
from matrix_source import emit, digest, open_review, HERE, require, documents
from matrix_checks import Compare, read, sign, rows, one, support, calendar

MAIN = {"A": "TA", "B": "BY", "C": "TC"}


def accounting(d, compare):
    def split(book, group="total", label="R"):
        return one(d["slices"], book=book, group=group, label=label)
    clocks = {}
    for book in [s["book"] for s in d["scores"]]:
        value = split(book)
        blocks = rows(d["clock"],book=book)
        require(len(blocks) == 2, "parts")
        total = one(d["scores"],book=book)
        compare(value["buy"], total["trades"])
        compare(value["net"], -value["fee"])
        compare(value["xs"], value["net"]-value["rf"])
        compare(value["fee"], value["buy"]*2/2001/17)
        compare(value["net"],one(d["trades"],book=book,group="all")["sum_net"])
        for g in ("t","year","month","quarter","part","regime","vol","liq","losses"):
            sections = rows(d["slices"],book=book,group=g)
            for k in ("net","fee","xs","rf","buy","sell","b"):
                compare(math.fsum(r[k] for r in sections), value[k])
        for table in ("hours","season","ticker_year","components"):
            compare(math.fsum(r["net"] for r in rows(d[table],book=book)),value["net"])
        for part in ("R1","R2","R"):
            c = [r for r in blocks if r["part"]==part or part=="R"]
            v = value if part=="R" else split(book,"part",part)
            sums = {k:math.fsum(r[k] for r in c) for k in ("k","entry_net","clean","reduced")}
            for src,dst in (("x","xs"),("funding","rf"),("fee","fee"),("n","buy"),("net","net")):
                compare(math.fsum(r[src] for r in c), v[dst])
            path = rows(d["path"],book=book)
            if part!="R":
                path = rows(path,part=part)
            compare(sum(r["n"] for r in path),v["buy"])
            compare(math.fsum(r["net_sum"] for r in path)/17,v["net"])
            clocks[book,part] = dict(v,**sums)
        for t in rows(d["tail"],book=book):
            compare(t["removed"]+t["left"],value["net"])
            if t["top"] == 5:
                compare(t["left"],clocks[book,"R"]["k"])
    for q in d["path"]:
        require(q["holding_sum"]==0 and q["holding_n"]==q["n"],"holding path")
        compare(q["before_sum"], math.fsum(q[k+"_sum"] for k in
                ("gap","pre_open","first","hour","wait_break","confirm","queue")))
    for r in d["differences"]:
        a,b = [clocks[r[k],r["part"]] for k in ("a","b")]
        for k in "net xs fee rf gn gi dv u k reduced entry_net clean".split():
            compare(r[k],a[k]-b[k])
        compare(r["gross"],r["gn"]+r["gi"]+r["dv"]+a["b"]-b["b"])
        compare(r["transfer"],r["k"]-r["reduced"])
        if r["part"] != "R":
            moved = rows(d["moves"],a=r["a"],b=r["b"],part=r["part"])
            compare(math.fsum(x["net"] for x in moved),r["entry_net"])
    for r in d["reserve"]:
        require(r["wanted"] == r["strict"]+r["denied"] and
                0 <= r["wanted"] <= r["accepted"] <= r["n"],"cash")
    return {k:sum(r[k] for r in d["reserve"]) for k in ("n","accepted","wanted","strict","denied")}


def decisions(d,compare):
    for r in d["stage"]:
        a = r["book"]
        family = a.startswith("E_")
        part = r["part"]
        p = a[-1]
        checks = [x for x in rows(d["support"],part=part,required=True,combined=family)
                  if x["label"].startswith(p+"_")]
        require(len(checks) == r["eligible"] == r["sufficient"] and not r["underpowered"],"stage")
        unknown = set(x["label"] for x in checks if not x["agreement"])
        require(unknown == set(filter(None,r["unstable"].split(","))),"unstable")
        result = "REJECT" if any(v["sign"] <= 0 for v in checks) else "UNSTABLE" if unknown else "POSITIVE"
        require(result == r["required"], "conditional verdict")
        pair = one(d["differences"],a=a,b=("E_" if family else "")+MAIN[p],part=part)
        for k in ("net","gross","x","k","clean"):
            compare(r[k],pair["xs" if k=="x" else k])
        single = one(d["clock"],book=p,part=part)
        require(r["day"] == (single["net"]>0 and single["x"]>0) and r["money"]==bool(not r["failed"]),"money")
    scores = {r["book"]:r for r in d["scores"]}
    edges = {}
    expected = {(a,b) for a,x in scores.items() for b,y in scores.items()
                if a!=b and x["family"] and x["family"]==y["family"]}
    for r in d["fronts"]:
        a,b = r["a"],r["b"]
        signs = []
        for f in ("sh","annual","dd","days"):
            delta = Q(scores[b][f])-Q(scores[a][f])
            sides = [Q(r[role+"_"+f]) for role in ("author","independent")]
            require(all(sign(x)==r["sign_"+f] for x in [delta,*sides]), "coordinate")
            signs.append(sign(delta))
        edge = min(signs)>=0 and max(signs)>0
        require(r["edge"]==edge, "edge")
        edges[a,b]=edge
    require(set(edges)==expected and len(expected)==288,"front")
    for a in scores:
        if scores[a]["family"]:
            above={b for u,b in edges if u==a and edges[u,b]}
            require(above==set(filter(None,scores[a]["superior"].split(","))),"dominated")
    return sum(edges.values())


def masks(d,compare):
    def get(x,y):
        return one(d["slices"],book=x,group="year",label=str(y))
    fund = {p:[round((get(p,y)["net"]-get(q,y)["net"])*10**12) for y in range(2015,2022)]
            for p,q in MAIN.items()}
    for n in (7,4):
        stats = []
        for bits in product((1,-1),repeat=n):
            signs = bits if n==7 else [bits[k//2] for k in range(7)]
            trial = []
            for p,annual in fund.items():
                years = [a*b for a,b in zip(annual,signs)]
                trial.append(min(Q(sum(years[lo:hi]),sum(get(p,2015+j)["dates"]
                         for j in range(lo,hi))*10**12) for lo,hi in ((0,4),(4,7))))
            stats.append(trial)
        for i,p in enumerate(fund):
            r=one(d["adjustment"],book=p,masks=len(stats))
            count = sum(x[i]>=stats[0][i] for x in stats)
            high = sum(max(x)>=stats[0][i] for x in stats)
            require((count,high)==(r["n"],r["nmax"]) and r["N"] is None,"masks")
            compare(r["observed"],stats[0][i])
            compare(r["raw"],count/len(stats))
            compare(r["maxT"],high/len(stats))
            base=one(d["maxT"],book=p,masks=len(stats))
            require(all(r[k]==base[k] for k in ["observed","n","nmax","holm"]), "multiplicity")


if __name__=="__main__":
    require(open_review()==["START","HEADERS"],"unique review")
    emit("CHECK",code={x:digest((HERE/x).read_bytes()) for x in ("matrix_review.py","matrix_checks.py")})
    try:
        documents()
        d=read()
        compare=Compare()
        result=dict(ready=calendar(d),weights=support(d,compare),cash=accounting(d,compare),
                    edges=decisions(d,compare))
        masks(d,compare)
        emit("PASS",**result,checks=compare.n,maximum=compare.maximum,files=len(d),rows=sum(map(len,d.values())))
        print(result,compare.n,compare.maximum)
    except BaseException as exc:
        emit("STOP",cause=repr(exc))
        raise
