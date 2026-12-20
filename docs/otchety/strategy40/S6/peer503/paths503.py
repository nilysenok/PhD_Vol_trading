"""Cross-table controls independent of the two order classifiers."""
from fractions import Fraction
from itertools import permutations
from math import fsum
import pandas as pd

from cash503 import DAYS, TARGET
from support503 import BASE, DIRECT, PREFIXES, PARTS, require


def graph(edges,values):
    stored=edges.set_index(["a","b"]).to_dict("index")
    require(len(edges)==len(stored)==242,"242 edges")
    differences=0
    for names in (DAYS,("E_REF",*("E_"+x for x in DAYS))):
        for a,b in permutations(names,2):
            row=stored[a,b]
            require(row["status"]=="AGREE","agreement")
            for role in ("author","independent"):
                vector=[]
                for k in TARGET:
                    delta=Fraction(row[role+"_"+k])
                    vector.append(delta)
                    require(delta==-Fraction(stored[b,a][role+"_"+k]),"reverse edge")
                    expected=Fraction(values[b][k])-Fraction(values[a][k])
                    if role=="author":
                        require(delta==expected,"score difference")
                    else:
                        differences+=int((delta>0)-(delta<0)!=(expected>0)-(expected<0))
                        require(abs(delta-expected)<=4.e-12,"peer scores")
                require((min(vector)>=0 and max(vector)>0)==row[role]==row["unanimous"],"edge")
    return differences


def first(t):
    rights=t["rights"].loc[~t["rights"].night.astype(bool)]
    counts=rights.groupby(["book","part"]).n.sum().to_dict()
    w=t["windows"]
    signals=t["opportunity"]
    eligible=signals.loc[signals.rule=="ELIGIBLE"].groupby(["book","part","t"]).n.sum().to_dict()
    summary={}
    for part,(start,end) in zip(PARTS,[("2015-01-01","2018-12-31"),("2019-01-01","2021-12-30")]):
        n=len(pd.bdate_range(start,end))*17
        q=w.loc[w.part==part]
        seen=0
        for slot in (10,20,30,40):
            v=q.loc[q.t==slot]
            require(v.n.sum()==n,"calendar")
            later=v.loc[v.state=="LATER_Q","n"].sum()
            require(later<=seen,"later Q without earlier Q")
            chosen=v.loc[v.state=="Q","n"].sum()
            require(eligible.get(("Q",part,slot),0)==chosen,"first Q")
            seen+=chosen
            for k in DIRECT:
                ids=[eligible.get((k+suffix,part,slot),0) for suffix in ("","R","P")]
                require(ids[0]+ids[1]==ids[2]<=chosen,"opposite orders")
            require(eligible.get(("CP",part,slot),0)<=eligible.get(("CQ",part,slot),0)<=chosen,"CQ")
        require(seen<=n,"more than one window")
        summary[part]=dict(universe=n,first=int(seen),later=int(q.loc[q.state=="LATER_Q","n"].sum()),
                           missing=int(q.loc[q.state=="MISSING","n"].sum()))
        for b in DAYS:
            by=signals.loc[(signals.part==part)&(signals.book==b)]
            require(by.n.sum()==n and by.loc[by.t==0,"n"].sum()==n-seen,"opportunity")
            total=by.loc[by.rule=="ELIGIBLE","n"].sum()
            for p in PREFIXES:
                require(counts.get((p+b,part),0)==total,"requests")
    return summary


def partition(t,summary,near):
    orders=t["orders"]
    record=t["record"]
    funnel=t["funnel"]
    rights=t["rights"].loc[~t["rights"].night.astype(bool)]
    counts=rights.groupby(["book","part"]).agg({"n":"sum","fills":"sum"}).to_dict("index")
    zero={"n":0,"fills":0}
    out={}
    for part in PARTS:
        for p in PREFIXES:
            fill=lambda b:counts.get((p+b,part),zero)
            flows={}
            for name in BASE:
                bucket=funnel.loc[(funnel.book==p+name)&(funnel.part==part)]
                require(bucket.n.sum()==summary[part]["universe"],"funnel coverage")
                flows[name]=bucket
                for field,b in [("side",name),("base",BASE[name])]:
                    require(bucket[field+"_n"].sum()==fill(b)["fills"],"paid")
                m=t["support"].loc[lambda x:(x.book==p+name)&(x.part==part)].iloc[0]
                for reason,side in (("DIRECT","yes"),("REVERSE" if name in DIRECT else "DECLINED","no")):
                    ok=bucket.loc[bucket.reason==reason]
                    require(ok.n.sum()==m[side+"_raw_n"],"control buys")
                    require(ok.base_n.sum()==ok.n.sum(),"base buys")
                    if reason!="DECLINED":
                        tag="side" if reason=="DIRECT" else "reverse"
                        require(ok[tag+"_n"].sum()==ok.n.sum(),"selected buys")
                        near(fsum(ok[tag+"_net"]),fsum(ok.base_net),"buy value")
            for name in DIRECT:
                x=flows[name]
                slices=[]
                for suffix,col in (("","side"),("R","reverse")):
                    y=orders.loc[(orders.book==p+name+suffix)&(orders.part==part)]
                    require(((y.nx>=1)&(y.ny>=1)&(y.nx+y.ny<=5)).all(),"counts")
                    require(y.n.sum()==fill(name+suffix)["n"] and y.side_n.sum()==fill(name+suffix)["fills"],"orders")
                    near(fsum(y.side_net),fsum(x[col+"_net"]),"order value")
                    slices.append(y)
                both=pd.concat(slices,ignore_index=True)
                require(both.base_n.sum()==fill(name+"P")["fills"],"pooled orders")
                near(fsum(both.base_net),fsum(x.base_net),"pooled value")
                where=lambda k:int(both.loc[both[k].astype(bool),"n"].sum())
                out[p+name+"_"+part]=dict(n=int(both.n.sum()),flips=where("flip"),
                    between=where("between"),after=where("after"),
                    extra=int(both.loc[both.nx+both.ny>2,"n"].sum()))
            z=record.loc[(record.book==p+"CQ")&(record.part==part)]
            require(z.n.sum()==fill("CQ")["n"] and z.CQ_n.sum()==fill("CQ")["fills"],"CQ count")
            require(z.loc[z.hit.astype(bool),"n"].sum()==fill("CP")["n"] and
                    z.CP_n.sum()==fill("CP")["fills"],"CP count")
            for col,tag in (("CQ","base"),("CP","side")):
                near(fsum(z[col+"_net"]),fsum(flows["CP"][tag+"_net"]),"record amount")
            for r in z.itertuples():
                require(r.grid in ("BOTH","AUTO_U","AUTO_BIN","GRID_HIT","NEVER_BIN","GRID_MISS"),"grid")
                if r.grid!="BOTH":
                    require(bool(r.hit)==(r.grid in ("AUTO_U","AUTO_BIN","GRID_HIT")),"feasible record")
                require(r.hit or r.CP_n==0,"no record")
            out[p+"CP_"+part]=dict(n=int(z.n.sum()),grid={k:int(g.n.sum()) for k,g in z.groupby("grid")})
    return out


def stages(t,pairs,scores,support,near):
    def passes(v):
        return bool(v.net>0 and v.xs>0 and v.k>=0 and v.clean>0)
    out={}
    rows=t["stage"].set_index(["book","part"]).to_dict("index")
    require(len(rows)==len(t["stage"])==12,"stage keys")
    for p in PREFIXES:
        for d in DIRECT:
            a=p+d
            for part in PARTS:
                r=rows[a,part]
                info={}
                for b,col in [(a+"R","money"),(a+"P","pooled"),(p+"Q","simple")]+([("E_REF","evening")] if p else []):
                    v=pairs[a,b,part]
                    require(r[col]==passes(v),"money gate")
                    info[b]=dict(passed=passes(v),net=100*v.net,gross=100*v.gross,saved=-100*v.fee,
                                 x=100*v.xs,k=100*v.k,clean=100*v.clean)
                v=pairs[a,a+"R",part]
                for k,m in (("net","net"),("xs","x"),("k","k"),("clean","clean")):
                    near(getattr(v,k),r[m],"stage amount")
                for suffix,field,sign in [("","coverage","sign"),("_visits","visits","visits_sign")]:
                    q=support[a+suffix+"_"+part]
                    value=q["bps"]
                    require(r[field]==q["status"] and (pd.isna(r[sign]) if value is None else
                            r[sign]==(value>0)-(value<0)),"stage support")
                if d=="C":
                    require(support[p+"CP_"+part]["complete"]==r["record_coverage"],"stage record")
                require(r["target"]==sum(scores[a][k]>=v for k,v in TARGET.items()),"targets")
                require(r["reference"]==sum(scores[a]["gate_"+k] for k in ("sh","positive","w5","dd","measure")),
                        "primary gates")
                out[a+"_"+part]=info
    return out
