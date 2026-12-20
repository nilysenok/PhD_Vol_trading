"""Audit signed aggregate tables. All calculations run on in-memory tables only."""
from fractions import Fraction
from itertools import permutations
from math import fsum
import pandas as pd
from schema505 import HERE,digest,require
from precision505 import support,direction,PARTS,PREFIXES
from cash505 import verify_cash,reconcile,flags,Check,BOOKS,DAYS,TARGET,masks


def code():
    return {f:digest((HERE/f).read_bytes()) for f in
            ("review505.py","cash505.py","precision505.py","schema505.py","reader505.py")}


def graph(t,scores,real):
    rows=t["dominance"].set_index(["a","b"]).to_dict("index")
    require(len(rows)==len(t["dominance"])==288,"dominance checks")
    changed=[]
    for groups in (DAYS,("E_REF",*("E_"+x for x in DAYS))):
        for a,b in permutations(groups,2):
            r=rows[a,b]
            for side in ("author","independent"):
                vector=[]
                for name in TARGET:
                    v=Fraction(r[side+"_"+name])
                    require(v==-Fraction(rows[b,a][side+"_"+name]),"reverse edge")
                    require(r[side+"_sign_"+name]==direction(v),"axis sign")
                    expected=Fraction(scores[b][name])-Fraction(scores[a][name])
                    if side=="author":
                        require(v==expected,"edge delta")
                    elif direction(v)!=direction(expected):
                        changed.append([a,b,name])
                    vector.append(v)
                require((min(vector)>=0 and max(vector)>0)==bool(r[side+"_edge"])==bool(r["edge"])
                        and not r["changed"],"dominance")
    require(not changed if real else [v[2] for v in changed]==["annual"]*4,"coordinates")
    return changed


def selection(t,real):
    windows=t["windows"]
    opportunities=t["opportunity"]
    out={}
    for part in PARTS:
        w=windows[windows.part==part]
        count=w.groupby("t").n.sum()
        require(len(count)==6 and count.nunique()==1,"six windows")
        total=int(count.iloc[0])
        choices=int(w.chosen.sum())
        for b in DAYS:
            q=opportunities[opportunities.part.eq(part)&opportunities.book.eq(b)]
            require(q.n.sum()==total and q.loc[q.t.ne(0),"n"].sum()==choices,"chosen slots")
        out[part]=dict(keys=total,chosen=choices,later=int(w.later.sum()))
    require(sum(v["keys"] for v in out.values())==31042,"business days")
    for x in t["funnel"].itertuples():
        require(0<=x.filled<=x.accepted<=x.n and 0<=x.rejected<=x.n,"funnel")
    return out


def reserves(t,real):
    r=t["reserve"]
    require((r.wanted==r.strict+r.wanted_lost+r.own_denial).all(),"second capital account")
    require((r.need_full<=r.accepted).all() and (r.reserve_denied<=r.accepted).all(),"first account")
    out={}
    for b in ("M","E_M","A","B","C","E_A","E_B","E_C"):
        q=r[r.book==b]
        out[b]={c:int(q[c].sum()) for c in ("n","accepted","wanted","need_full","different","strict",
               "wanted_lost","own_denial","reserve_denied","first_lost")}
        out[b]["retained_net"]=fsum(q.retained_net)
    if not real:
        z=out["E_M"]
        require([z[c] for c in ("accepted","wanted","need_full","different","strict","wanted_lost",
                "own_denial","reserve_denied")]==[4165,3150,2187,2178,1521,1062,567,2187],"synthetic reserves")
    return out


def effects(t,cash,near):
    components=t["components"]
    for row in components.itertuples():
        near(row.gross-row.fee,row.net,"net per action")
        near(row.net-row.removed,row.k,"K per action")
    for b,z in components.groupby("book"):
        for field in ("gross","fee","net","k"):
            near(cash[b,"R"][field],fsum(z[field]),"component "+field)
    for row in t["states"].itertuples():
        q=components.loc[(components.book==row.book)&(components.state==row.state)&
                         (components.part==row.part)&(components.kind=="AGAIN")]
        require(row.n==q.n.sum() and row.supported==(row.dates>=20 and row.stocks>=5),"second support")
        for field in ("gross","fee","net"):
            near(getattr(row,field),fsum(q[field]),"second trade "+field)
        if row.n:
            for field,amount in (("unit",row.net),("hurdle",row.fee)):
                near(getattr(row,field)*row.n*2000/2001/17/10000,amount,"per nominal "+field)
        else:
            require(pd.isna(row.unit) and pd.isna(row.hurdle),"no executions")
    return {"components":len(components),"states":len(t["states"])}


def tails(t,near):
    table=t["tail"].set_index(["book","top"]).to_dict("index")
    require(len(table)==78,"withdrawals")
    count=0
    for (a,b),d in t["moves"].groupby(["a","b"]):
        for level in (1,5,10):
            x,y=table[a,level],table[b,level]
            require(d["out_a_"+str(level)].sum()==x["n"] and d["out_b_"+str(level)].sum()==y["n"],"out list")
            z=fsum(d["out_unique_"+str(level)])+fsum(d["out_common_"+str(level)])
            near(x["removed"]-y["removed"],z,"removed sums")
            near(x["left"]-y["left"],fsum(d.net)-z,"retained sums")
            count+=1
    return count


def economic(t,net,near):
    results={}
    for r in t["stage"].itertuples():
        v=net[r.book,r.control,r.part]
        for k,m in (("net","net"),("xs","x"),("k","k"),("clean","clean"),("gross","gross")):
            near(getattr(v,k),getattr(r,m),"stage amounts")
        test=r.book if not r.book.endswith("C") else r.book+"_M"
        x=t["support"].loc[lambda f:f.book.eq(test)&f.part.eq(r.part)].iloc[0]
        require(x.status==r.coverage,"coverage")
        if x.weight:
            require((r.sign,r.fresh,r.exact,r.agreement)==(x.sign,x.fresh,x.exact,x.agreement),"votes")
        results[r.book+"_"+r.part]=dict(required=r.required,control=r.control,failed=r.failed,
                 net=r.net,k=r.k,x=r.x,clean=r.clean,gross=r.gross,saved=-v.fee)
    require(len(results)==12,"six central paths")
    return results


def audit(t,attempts):
    real=attempts is not None
    near=Check()
    cash,omitted=verify_cash(t,near)
    def scores():
        points,front=flags(t,near)
        return dict(front=front,changed=graph(t,points,real))
    def amount():
        pairs,altered=reconcile(t,cash,near)
        return dict(moves=altered,stage=economic(t,pairs,near))
    tests=[("support",lambda:support(t,real)),("signs",lambda:masks(t,attempts,near)),
           ("timing",lambda:selection(t,real)),("capacity",lambda:reserves(t,real)),
           ("graphs",scores),("economic",amount),("effects",lambda:effects(t,cash,near)),
           ("tails",lambda:tails(t,near))]
    result={}
    for k,fn in tests:
        try:
            result[k]=fn()
        except (ValueError,TypeError,KeyError,AttributeError) as e:
            if real:
                raise
            result[k]=dict(diagnostic=repr(e)[:250])
    return dict(numeric=near.count,peak=near.peak,**result)
