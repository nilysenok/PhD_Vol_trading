"""One interpretation of public aggregates, without access to individual trades or market history."""
from fractions import Fraction
from itertools import permutations
from math import fsum
import pandas as pd
from schema504 import HERE,digest,require
from precision504 import support,direction,PARTS,PREFIXES
from cash504 import verify_cash,reconcile,flags,Check,BOOKS,DAYS,TARGET,masks


def code():
    return {f:digest((HERE/f).read_bytes()) for f in
            ("review504.py","cash504.py","precision504.py","schema504.py","reader504.py")}


def graph(t,scores):
    rows=t["dominance"].set_index(["a","b"]).to_dict("index")
    require(len(rows)==len(t["dominance"])==288,"dominance checks")
    changed=0
    for groups in (DAYS,("E_REF",*("E_"+x for x in DAYS))):
        for a,b in permutations(groups,2):
            r=rows[a,b]
            for side in ("author","independent"):
                vector=[]
                for name in TARGET:
                    v=Fraction(r[side+"_"+name])
                    require(v==-Fraction(rows[b,a][side+"_"+name]),"reverse edge")
                    expected=Fraction(scores[b][name])-Fraction(scores[a][name])
                    if side=="author":
                        require(v==expected,"edge delta")
                    else:
                        changed+=int(direction(v)!=direction(expected))
                    vector.append(v)
                require((min(vector)>=0 and max(vector)>0)==bool(r["edge"]),"dominance")
    return changed


def selection(t,near):
    opportunities=t["opportunity"]
    eligible=opportunities[opportunities.rule=="ELIGIBLE"].groupby(["book","part","t"]).n.sum().to_dict()
    shapes=t["shapes"]
    result={}
    for part in PARTS:
        w=t["windows"].loc[t["windows"].part.eq(part)]
        n=0
        for slot in (16,32):
            h=w[w.t==slot]
            q=eligible.get(("Q",part,slot),0)
            require(h.loc[h.state=="Q","n"].sum()==q and h.loc[h.state=="LATER_Q","n"].sum()<=n,
                    "earliest signal")
            n+=q
            for b in "ABC":
                s=shapes.loc[shapes.branch.eq(b)&shapes.part.eq(part)&shapes.t.eq(slot)]
                require(s.n.sum()==q,"all Q")
                near(fsum(s.w2)-fsum(s.w1),fsum(s.h)-fsum(s.l),"width changes")
                require(s.loc[s.accepted,"n"].sum()==eligible.get((b,part,slot),0),"accepted shape")
            for p in PREFIXES:
                for k in ("Q","T"):
                    z=t["amplitude"].loc[lambda r:r.part.eq(part)&r.book.eq(p+k)&r.t.eq(slot)]
                    require(z.n.sum()==eligible.get((k,part,slot),0),"amplitude")
        for day in DAYS:
            s=sum(eligible.get((day,part,x),0) for x in (16,32))
            for prefix in PREFIXES:
                rights=t["rights"]
                d=rights[~rights.night.astype(bool)&rights.book.eq(prefix+day)&rights.part.eq(part)]
                require(d.n.sum()==s,"book decision")
        result[part]=dict(first=int(n),later=int(w.loc[w.state=="LATER_Q","n"].sum()),
               votes={b:int(sum(eligible.get((b,part,x),0) for x in (16,32))) for b in DAYS})
    return result


def economic(t,net,near):
    results={}
    for r in t["stage"].itertuples():
        v=net[r.book,r.control,r.part]
        for k,m in (("net","net"),("xs","x"),("k","k"),("clean","clean"),("gross","gross")):
            near(getattr(v,k),getattr(r,m),"stage amounts")
        x=t["support"].loc[lambda f:f.book.eq(r.book)&f.part.eq(r.part)].iloc[0]
        require(x.status==r.coverage,"coverage")
        if x.weight:
            require((r.sign,r.fresh,r.exact,r.agreement)==(x.sign,x.fresh_sign,x.exact_sign,x.agreement),"votes")
        results[r.book+"_"+r.part]=dict(required=r.required,control=r.control,failed=r.failed,
                 net=r.net,k=r.k,x=r.x,clean=r.clean,gross=r.gross,saved=-v.fee)
    require(len(results)==12,"six central paths")
    return results


def audit(t,attempts):
    near=Check()
    cash,omitted=verify_cash(t,near)
    power=support(t,omitted,near,attempts is not None)
    tests=[("signs",lambda:masks(t,attempts,near)),("timing",lambda:selection(t,near))]
    def scores():
        points,front=flags(t,near)
        return dict(front=front,changed=graph(t,points))
    def amount():
        pairs,altered=reconcile(t,cash,near)
        return dict(moves=altered,stage=economic(t,pairs,near))
    tests+= [("graphs",scores),("economic",amount)]
    result={}
    for k,fn in tests:
        try:
            result[k]=fn()
        except (ValueError,TypeError,KeyError,AttributeError) as e:
            if attempts is not None:
                raise
            result[k]=dict(diagnostic=repr(e)[:250])
    return dict(numeric=near.count,peak=near.peak,**power,**result)
