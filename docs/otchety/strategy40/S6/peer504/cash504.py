"""Reconcile monetary aggregates, retained exposure, pooled controls and exact rank comparisons."""
from collections import defaultdict
from itertools import product
from math import fsum
from fractions import Fraction
from precision504 import PREFIXES,PARTS,require
DIRECT='ABC'
BASE=dict(A='AT',B='BI',C='CX')

DAYS = ("Q","T","AT","A","BA","BI","BN","B","CH","CX","CL","C")
BOOKS = ("REF118","E_REF",*DAYS,*("E_"+d for d in DAYS))
TARGET = dict(sh=1.28,annual=1.8,dd=-1.9,days=57.8)


class Check:
    def __init__(self):
        self.peak=0.
        self.count=0

    def __call__(self,a,b,label):
        delta=abs(a-b)
        require(delta<=2.e-12,(label,a,b))
        self.peak=max(float(delta),self.peak)
        self.count+=1


def flags(t,near):
    rows=t["scores"].set_index("book").to_dict("index")
    margins=t["margins"].set_index("book").to_dict("index")
    require(set(rows)==set(BOOKS) and set(rows)==set(margins), "book identities")
    front=[]
    for b,v in rows.items():
        require(v["gate_sh"]==(v["sh"]>=1.5) and v["gate_w5"]==(v["w5"]>=.7), "primary")
        require(v["gate_positive"]==(min(v["sh_"+str(y)] for y in range(2015,2022))>0), "years")
        for k,threshold in TARGET.items():
            near(v[k]-threshold,margins[b][k],"margin")
            require((v[k]>=threshold)==v["target_"+k], "target")
        if b=="REF118":
            continue
        superior=[]
        for c,x in rows.items():
            if c==b or c=="REF118" or c.startswith("E_")!=b.startswith("E_"):
                continue
            diffs=[Fraction(x[k])-Fraction(v[k]) for k in TARGET]
            if min(diffs)>=0 and max(diffs)>0:
                superior.append(c)
        require(v["dominated"]==len(superior),"dominance")
        if not superior:
            front.append(b)
    return rows,front


def verify_cash(t,near):
    by=t["ticker_year"].copy()
    by["year"]=by.year.astype(str)
    require(len(by)==len(BOOKS)*17*7 and not by.duplicated(["book","t","year"]).any() and
            set(by.book)==set(BOOKS) and by.t.nunique()==17 and
            set(by.year)==set(map(str,range(2015,2022))),"year and stock keys")
    for r in by.itertuples():
        near(r.gn+r.gi+r.b+r.dv,r.net+r.fee,"cash")
        near(r.net,r.loss+r.profit,"profit and loss")
        near(r.net,r.rf+r.xs,"financing")
        near(r.fee,r.u*.0005,"commission")
    totals,omitted={},{}
    seg=t["clock"].set_index(["book","part"]).to_dict("index")
    groups=t["slices"].query("group in ['total','part']").set_index(["book","label"]).to_dict("index")
    cols=("net","xs","fee","rf","gn","gi","b","dv","buy","sell","u","forced","open_day")
    for b,all_rows in by.groupby("book"):
        for p in ("R",*PARTS):
            z=all_rows if p=="R" else all_rows[(all_rows.year<"2019")== (p=="R1")]
            f=groups[b,p]
            values=totals[b,p]={c:fsum(z[c]) for c in cols}
            for c in cols:
                near(values[c],f[c],"slices "+c)
            values.update(gross=f["net"]+f["fee"],clean=f["net"]-f["forced"]-f["open_day"])
            if p!="R":
                for axis in ("year","t"):
                    for key,removed in z.groupby(axis):
                        for c,field in (("x","xs"),("net","net")):
                            omitted[b,p,key,c]=f[field]-fsum(removed[field])
            legs=[seg[b,q] for q in PARTS if q==p or p=="R"]
            for x,y in (("net","net"),("xs","x"),("fee","fee"),("rf","funding"),("buy","n"),("clean","clean")):
                near(values[x],fsum(r[y] for r in legs),"totals "+x)
            values["k"]=fsum(r["entry_net"]-r["entry_out"] for r in legs)
            values["reduced"]=fsum(r["net"]-r["financial_out"] for r in legs)
            for x in ("k","reduced"):
                near(values[x],fsum(r[x] for r in legs),"retained "+x)
            if p=="R":
                near(values["k"],values["reduced"],"withdrawal over full calendar")
    return totals,omitted


def reconcile(t,cash,near):
    pairs={}
    for r in t["differences"].itertuples():
        x,y=cash[r.a,r.part],cash[r.b,r.part]
        key=r.a,r.b,r.part
        require(key not in pairs, "duplicate comparison")
        pairs[key]=r
        for c in ("net","gross","fee","k","reduced","rf","xs","clean","u","gn","gi","dv"):
            near(x[c]-y[c],getattr(r,c),"pair "+c)
        near(x["b"]-y["b"],r.gross-r.gn-r.gi-r.dv,"body")
    require(len(pairs)==58*3,"pair coverage")
    for (a,b),d in t["moves"].groupby(["a","b"]):
        near(fsum(d.net),pairs[a,b,"R"].net,"move net")
        near(fsum(d.plus),cash[a,"R"]["net"],"move left")
        near(fsum(d.minus),cash[b,"R"]["net"],"move right")
        for state,right in (("LOST",a),("ADDED",b)):
            if {"LOST","ADDED"}.intersection(d.state):
                near(d.loc[d.state!=state,"n"].sum(),cash[right,"R"]["buy"],"move count")
    altered={}
    for b,z in t["composition"].groupby("book"):
        near(cash["E_"+b,"R"]["net"]-cash["E_REF","R"]["net"]-cash[b,"R"]["net"],fsum(z.net),"assembly")
        altered[b]=int(z.loc[z.combined!=z.alone,"n"].sum())
    return pairs,altered


def signs(deltas,counts,size):
    cut=4 if size==128 else 2
    div=sum(counts[:4]),sum(counts[4:])
    vectors=[]
    for changes in deltas:
        vals=[round(d*10**12) for d in changes]
        if size==16:
            vals=[sum(vals[i:i+2]) for i in range(0,7,2)]
        vectors.append(vals)
    cases=[]
    for mask in product([1,-1],repeat=len(vectors[0])):
        nums=[]
        for row in vectors:
            v=[a*b for a,b in zip(row,mask)]
            nums.append(min(Fraction(sum(v[:cut]),div[0]),Fraction(sum(v[cut:]),div[1])))
        cases.append(nums)
    return [(sum(r[i]>=bound for r in cases),sum(max(r)>=bound for r in cases),float(bound/10**12))
            for i,bound in enumerate(cases[0])]


def masks(t,attempts,near):
    years=t["slices"].query("group=='year'").set_index(["book","label"]).to_dict("index")
    dates=[str(y) for y in range(2015,2022)]
    counts=[years["A",d]["dates"] for d in dates]
    require((sum(counts)==1765 if attempts is not None else min(counts)>0) and all(v["dates"]==years["A",d]["dates"] for (k,d),v in years.items()),"dates")
    deltas=[[years[a,d]["net"]-years[BASE[a],d]["net"] for d in dates] for a in DIRECT]
    a=t["maxT"].set_index(["book","masks"]).to_dict("index")
    z=t["search"].set_index(["book","masks"]).to_dict("index")
    require(len(a)==len(z)==6, "masks")
    out={}
    for n in (128,16):
        res=signs(deltas,counts,n)
        bound=0
        for j,(i,(raw,peak,obs)) in enumerate(sorted(enumerate(res),key=lambda q:q[1][0])):
            k=DIRECT[i]
            bound=max(bound,min(1,(3-j)*raw/n))
            for mapping in (a,z):
                v=mapping[k,n]
                require(v["n"]==raw and v["nmax"]==peak and v["holm"]==bound,"mask counts")
                near(obs,v["observed"],"estimate")
            if attempts is None:
                require(all(x is None for x in (z[k,n]["N"],a[k,n]["attempts"],z[k,n]["search"],a[k,n]["guard"])), "fixture counter")
            else:
                require(z[k,n]["N"]==a[k,n]["attempts"]==attempts and
                        z[k,n]["search"]==a[k,n]["guard"]==min(1,attempts*raw/n),"bound")
            out[k+"_"+str(n)]=[raw,peak,bound]
    return out
