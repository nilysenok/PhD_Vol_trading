"""Accounting and exposure identities on aggregate S5-07 records."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import permutations, product
from math import fsum
from model_s507 import DAY,BOOKS,MAIN,WEIGHT,PARTS,YEARS,check,index,real,natural,ratio,flag,same,pairings,tests

PERIODS=("R","R1","R2")
AXES=("entry","financial")
GOALS=("sh","annual","dd","days")


def amount(r):
    for k in ("net","rf","xs","gn","gi","b","dv","fee","exp"):
        real(r[k])
    same(r["net"],fsum((r["gn"],r["gi"],r["b"],r["dv"],-r["fee"])),"net identity")
    same(r["xs"],r["net"]-r["rf"],"price of capital")
    check(r["exp"]>=0 and r["fee"]>=0,"use of capital")


def contrast(rec,left,right):
    for k in ("net","gn","gi","dv","fee","rf","xs","u","exp"):
        same(rec[k],left[k]-right[k],"book delta "+k)
    body=fsum((rec["gross"],-rec["gn"],-rec["gi"],-rec["dv"]))
    same(body,left["b"]-right["b"],"body reconstructed")
    same(rec["gross"],rec["net"]+rec["fee"],"fee effect")
    same(rec["xs"],rec["net"]-rec["rf"],"capital effect")
    return body


def fronts(raw,summary):
    keys=index(raw,("a","b"))
    other=["E_REF",*("E_"+x for x in DAY)]
    required=set(permutations(DAY,2))|set(permutations(other,2))
    check(len(required)==288 and set(keys)==required,"directed family")
    better=defaultdict(set)
    for (a,b),r in keys.items():
        signs=[]
        for k in GOALS:
            exact=Q(real(summary[b][k]))-Q(real(summary[a][k]))
            check(ratio(r["author_"+k])==exact,"author coordinate")
            alt=ratio(r["independent_"+k])
            s=int(exact>0)-int(exact<0)
            check(type(r["sign_"+k]) is int and s==r["sign_"+k]==int(alt>0)-int(alt<0),"coordinate sign")
            check(ratio(keys[b,a]["independent_"+k])==-alt,"reverse direction")
            signs.append(s)
        edge=min(signs)>=0 and max(signs)>0
        check(flag(r["edge"])==edge,"edge")
        if edge:
            better[a].add(b)
    return {n:better[n] for n in DAY+other}


def masks(max_rows,adjust_rows,annual,dates,attempts=None):
    computed=tests(annual,dates,attempts)
    for rows,extra in ((max_rows,False),(adjust_rows,True)):
        source=index(rows,("book","masks"))
        check(set(source)==set(computed),"six masks")
        for key,x in source.items():
            ref=computed[key]
            for k in ("n","nmax"):
                check(natural(x[k])==ref[k],"exact tail count")
            for k in (("observed","holm","raw","maxT") if extra else ("observed","holm")):
                same(x[k],ref[k],"mask "+k)
            check(x["N" if extra else "attempts"]==attempts,"attempts")
            k="search" if extra else "guard"
            if attempts is None:
                check(x[k] is None,"artificial penalty")
            else:
                same(x[k],ref["search"],"search correction")
            if extra:
                check(x["binary"]==ref["binary"],"binary limit")


def paths(path_rows,timing):
    for rows,clock in ((path_rows,False),(timing,True)):
        for r in rows:
            n=natural(r["n"])
            check(n>0,"empty bucket")
            for k in r:
                if not k.endswith("_n"):
                    continue
                count=natural(r[k])
                z=r[k[:-2]+"_sum"]
                check(count<=n,"path frequency")
                if count:
                    real(z)
                else:
                    check(z is None,"zero sample")
            if clock:
                check(r["wait_minutes_n"]==n,"wait count")
                same(r["wait_minutes_sum"],10*n,"wait minutes")
                continue
            legs="gap pre_open hit next_bar last queue".split()
            check(all(r[k+"_n"]==n for k in [*legs,"net","before"]),"full price path")
            same(fsum(r[k+"_sum"] for k in legs),r["before_sum"],"log price path")
            if r["r_move_n"]==r["from_r_n"]==n:
                same(r["r_move_sum"]+r["from_r_sum"],r["hit_sum"],"intermediate price")
            if r["after_noon_n"]==r["noon_n"]==r["holding_n"]==n:
                same(r["holding_sum"],r["noon_sum"]+r["after_noon_sum"],"full post-entry path")


def reserves(rows):
    by=defaultdict(int)
    for r in rows:
        check(r["book"] in BOOKS[1:] and r["part"] in PARTS,"cash scope")
        n,a,w,k,d,z=map(natural,(r[x] for x in ("n","accepted","wanted","strict","denied","reserve_denied")))
        check(k+d==w<=a<=n and d<=z<=a,"execution and strict reserve")
        by[r["book"],r["part"]]+=w
    return by


def exchange(rows,changes):
    pairs=pairings()[1]
    values=index(rows,("a","b","part","axis"))
    check(set(values)=={(a,b,p,x) for a,b in pairs for p in PERIODS for x in AXES},"246 exchanges")
    for (a,b,p,axis),r in values.items():
        l,rgt=({k[len(side):]:v for k,v in r.items() if k.startswith(side)} for side in ("left_","right_"))
        for side in (l,rgt):
            n=natural(side["n"])
            same(side["nominal"],n*float(WEIGHT),"bought nominal")
            same(side["gross"],side["gap"]+side["body"]+side["payout"],"gross")
            same(side["net"],side["gross"]-side["fee"],"net")
            same(side["x"],side["net"]-side["rf"],"x")
            same(side["strict_x"],side["strict_net"]-side["strict_rf"],"strict x")
        same(r["delta"],l["net"]-rgt["net"],"net effect")
        same(r["gross"],l["gross"]-rgt["gross"],"pre-fee effect")
        same(r["saved"],rgt["fee"]-l["fee"],"commission difference")
        same(r["delta"],r["gross"]+r["saved"],"commission identity")
        if r["ratio"] is not None:
            same(r["delta"]*real(r["ratio"]),r["saved"],"fraction of result")
        else:
            check(r["delta"]==0,"missing ratio")
        x=changes[a,b,p]
        same(r["delta"]/17,x["net" if axis=="financial" else "entry_net"],"clock alignment")
        if axis=="financial":
            same(r["gross"]/17,x["gross"],"gross alignment")
            same(r["saved"]/17,-x["fee"],"fee alignment")
        if l["n"] and rgt["n"]:
            same(r["frequency"]+r["quality"],r["delta"],"frequency and quality")
        else:
            check(r["frequency"] is r["quality"] is None,"no joint count")
        w=min(l["load"],rgt["load"])
        check(w>=0,"load")
        for k in ("net","x"):
            y=r["same_"+k]
            if w:
                same(y,l[k]*w/l["load"]-rgt[k]*w/rgt["load"],"scaled")
            else:
                check(y is None,"undefined scaling")
    return values
