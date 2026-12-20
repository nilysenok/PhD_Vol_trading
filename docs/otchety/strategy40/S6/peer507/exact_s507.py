"""Rebuild S5-07 matched means and deletion contributions without any campaign-level data."""
from collections import Counter
from fractions import Fraction as Q
import json
from typing import NamedTuple
from model_s507 import WEIGHT,PARTS,check,natural,ratio,flag,index,same,real

CASH="money fresh exact gross fee rf x".split()
SIGNS="sign fresh exact".split()
MISSING="means contrasts prefix within contrast sign fresh exact agreement".split()
STAGES=("before","kept","lost","weighted")


def sign(x):
    return int(x>0)-int(x<0)


def unique(pairs):
    check(len(dict(pairs))==len(pairs),"repeated field")
    return dict(pairs)


def parse(s):
    check(type(s) is str,"serialized expression")
    return json.loads(s,object_pairs_hook=unique)


def read_means(r):
    """Three exact outcomes on each side. Missing averages are different from zeros."""
    w=natural(r["weight"])
    common=natural(r["common"])
    check(common<=natural(r["cells"]) and common<=w and bool(common)==bool(w),"common mass")
    enough=True
    for side in range(2):
        def count(group,field):
            return natural(r[group+str(side)+"_"+field])
        for k in ("raw","matched"):
            n=count(k,"n")
            for label in ("tickers","dates"):
                d=count(k,label)
                check(d<=n and bool(d)==bool(n) and d<=count("raw",label),"unique observations")
            check(count(k,"tickers")<=17,"universe")
        check(w<=count("matched","n")<=count("raw","n") and bool(w)==bool(count("matched","n")),"overlap")
        enough=enough and count("matched","dates")>=20 and count("matched","tickers")>=5
    check(r["status"]==("SUPPORTED" if enough else "INSUFFICIENT"),"support threshold")
    if w==0:
        check(all(r[f] is None for f in MISSING),"populated empty estimate")
        return None
    t=parse(r["means"])
    check(isinstance(t,list) and len(t)==2 and all(isinstance(z,list) and len(z)==3 for z in t),"means")
    means=tuple(tuple(ratio(s) for s in a) for a in t)
    for k,i in (("prefix",0),("within",1)):
        check(parse(r[k])==[str(a[i]-a[i+1]) for a in means],k)
    diffs=[v-u for u,v in zip(*means)]
    signs=[sign(d) for d in diffs]
    check(all(type(r[k]) is int and r[k]==s for k,s in zip(SIGNS,signs)),"individual signs")
    agreement=len(set(signs))==1
    check(flag(r["agreement"])==agreement,"stability")
    exact=[dict(agreement=agreement,signs=signs,ratios=[[str(t.numerator),str(t.denominator)] for t in diffs])]
    reported=parse(r["contrasts"])
    check(reported==exact and all(type(s) is int for s in reported[0]["signs"])
          and type(reported[0]["agreement"]) is bool,"contrast proof")
    same(r["contrast"],float(diffs[0]),"reported effect")
    return means


class Cell(NamedTuple):
    ticker: str
    year: int
    early: bool
    j: int
    length: int
    side: int
    n: int
    mass: int
    means: tuple


def reconstruct(rows,ref,names):
    key=("ticker","year","early","j","length")
    pairs=index(rows,(*key,"side"))
    total=natural(ref["weight"])
    items=[]
    for fields,r in pairs.items():
        t,y,early,j,length,s=fields
        check(t in names and natural(y) in PARTS[ref["part"]] and natural(s)<=1,"cell key")
        flag(early)
        check(natural(j)>0 and (natural(length)>0)==ref["label"].endswith("_R"),"slot and length")
        n=natural(r["n"])
        other=pairs.get((*fields[:-1],1-s))
        opp=0 if other is None else other["n"]
        mass=min(n,opp)
        check(n>0 and natural(r["opposite"])==opp and natural(r["mass"])==mass,"cell counts")
        check(ratio(r["weight"])==Q(mass,n),"per-observation weight")
        means=[]
        for k in CASH:
            a=ratio(r["sums_"+k])/(WEIGHT*n)
            check(a==ratio(r["mean_"+k]),"normalized cell")
            z=r["contribution_"+k]
            check((z is None) if not mass else total>0 and ratio(z)==a*mass/total,"normalized contribution")
            means.append(a)
        same(float(means[3]-means[4]),float(means[0]),"cell after fee")
        check(means[0]-means[5]==means[6],"cell after capital cost")
        items.append(Cell(*fields,n,mass,tuple(means)))
    return items


def side(cells,s,stage):
    check(stage in STAGES,"stage")
    group=[x for x in cells if x.side==s and (stage=="before" or bool(x.mass)==(stage!="lost"))]
    n=sum(x.n for x in group)
    names=len({x.ticker for x in group})
    weights=[x.mass if stage=="weighted" else x.n for x in group]
    mass=sum(weights)
    means=tuple(sum((x.means[j]*w for x,w in zip(group,weights)),Q())/mass
                for j in range(len(CASH))) if mass else None
    return n,names,mass,means


def check_exclusion(rec,cells):
    means=read_means(rec)
    check(rec["cells"]==len({x[:5] for x in cells}) and
          rec["common"]==sum(x.mass>0 and x.side==0 for x in cells),"cell support")
    for s in range(2):
        kept=[x for x in cells if x.side==s and x.mass]
        raw=[x for x in cells if x.side==s]
        for kind,slots in (("raw",raw),("matched",kept)):
            name=kind+str(s)
            check(rec[name+"_n"]==sum(x.n for x in slots)
                  and rec[name+"_tickers"]==len({x.ticker for x in slots}),"cell totals")
        check(sum(x.mass for x in kept)==rec["weight"],"mass")
        if means:
            for j in range(3):
                value=sum((x.mass*x.means[j] for x in kept),Q())
                check(value==rec["weight"]*means[s][j],"weighted numerator")
    return means


def numerators(w,means):
    if not w:
        check(means is None,"empty numerator")
        return (Q(),)*10
    a,b=means
    return (Q(w),*(w*v for v in (*a,*b,*(x-y for x,y in zip(b,a)))))


def omissions(ref,removed,cells,names):
    """Ticker and year are both true cell dimensions in this experiment."""
    full=numerators(ref["weight"],check_exclusion(ref,cells))
    groups=index(removed,["excluded"])
    years={str(i) for i in PARTS[ref["part"]]}
    check(len(names)==17 and set(groups)=={(k,) for k in names|years},"exclusions")
    for syms in (names,years):
        rows=[]
        for key in sorted(syms):
            rec=groups[key,]
            rest=[z for z in cells if z.ticker!=key and str(z.year)!=key]
            result=check_exclusion(rec,rest)
            for s in range(2):
                for stage in ("raw","matched"):
                    f=stage+str(s)+"_dates"
                    check(rec[f]<=ref[f],"dates cannot increase")
            rows.append(numerators(rec["weight"],result))
        check([sum(values) for values in zip(*rows)]==[(len(syms)-1)*x for x in full],"deletion identities")
    return full


def shapes(rows,cells):
    lookup=index(rows,("stage","side"))
    check(set(lookup)=={(k,s) for s in range(2) for k in STAGES},"four selection stages")
    for (stage,s),r in lookup.items():
        n,t,m,means=side(cells,s,stage)
        check(natural(r["n"])==n and natural(r["tickers"])==t and real(r["mass"])==m,"shape counts")
        check(natural(r["dates"])<=n and bool(r["dates"])==bool(n),"shape dates")
        for k in r:
            if k.endswith("_mass"):
                a=real(r[k])
                check(0<=a<=m+2.e-12 and bool(a)==(r[k[:-5]] is not None),"available mass")
        for j,k in enumerate(CASH):
            v=r["nominal_"+k]
            check(v is None if means is None else ratio(v)==means[j],"shape nominal")
        if m:
            same(real(r["net"])/float(WEIGHT),float(means[0]),"slot versus nominal")
        if stage in ("before","kept","lost","weighted") and m:
            same(real(r["net_mass"]),float(m),"complete net")


def coarse(rows,cells):
    totals=Counter()
    common=Counter()
    for x in cells:
        key=x.ticker,x.early,x.side
        totals[key]+=x.n
        if x.mass:
            common[key]+=x.n
    by=index(rows,("ticker","early","side"))
    check(set(by)==set(totals),"attrition groups")
    for k,r in by.items():
        t,c=natural(r["total"]),natural(r["common"])
        check(t==totals[k] and c==common[k] and natural(r["excluded"])==t-c,"attrition counts")
    cap=sum(min(common[t,e,0],common[t,e,1]) for t,e in {k[:2] for k in totals})
    check(sum(x.mass for x in cells if x.side==0)<=cap,"coarse bound")
    return cap
