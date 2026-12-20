"""Cross-check only aggregate reports. No historical sources or execution."""
import math
from fractions import Fraction
import pandas as pd


def audit(t,require):
    totals=t["slices"]
    halves=t["clock"].set_index(["book","part"])
    by=t["ticker_year"].copy()
    by["year"]=by.year.astype(int)
    require(len(by)==2380 and not by.duplicated(["book","t","year"]).any() and
            by.t.nunique()==17 and set(by.year)==set(range(2015,2022)),"calendar")
    by["part"]=by.year.map(lambda y:"R1" if y<2019 else "R2")
    checks=0
    peak=0.
    def near(a,b,tag):
        nonlocal checks,peak
        delta=abs(a-b)
        require(delta<=2.e-12,(tag,a,b))
        checks+=1
        peak=max(peak,float(delta))
    for row in by.itertuples():
        near(row.net,row.gn+row.gi+row.b+row.dv-row.fee,"cashflow")
        near(row.net,row.loss+row.profit,"profit and loss")
        near(row.xs,row.net-row.rf,"excess")
        near(row.fee,row.u*.0005,"fee")
    cash={}
    for book,g in by.groupby("book"):
        for part in ("R","R1","R2"):
            f=g if part=="R" else g[g.part==part]
            c=halves.loc[book] if part=="R" else halves.loc[[(book,part)]]
            p=totals.loc[(totals.book==book)&(totals.label==part)&totals.group.isin(["total","part"])]
            require(len(p)==1,"part totals")
            z={k:math.fsum(f[k]) for k in ("net","xs","fee","rf","gn","gi","b","dv","u","buy","sell")}
            for k,value in z.items():
                near(p[k].iloc[0],value,"slices "+k)
            for x,y in (("buy","n"),("fee","fee"),("net","net"),("xs","x"),("rf","funding")):
                near(z[x],math.fsum(c[y]),"clock "+x)
            z["gross"]=z["gn"]+z["gi"]+z["b"]+z["dv"]
            z["k"]=math.fsum(c.k)
            near(z["k"],math.fsum(c.entry_net)-math.fsum(c.entry_out),"K")
            cash[book,part]=z
    changes=t["differences"]
    require(len(changes)==120 and not changes.duplicated(["part","a","b"]).any(),"contrasts")
    for r in changes.itertuples():
        a,b=cash[r.a,r.part],cash[r.b,r.part]
        for k in ("gross","net","k","xs","gn","gi","dv","u","fee","rf"):
            near(a[k]-b[k],getattr(r,k),"pair "+k)
        near(r.gross-r.gn-r.gi-r.dv,a["b"]-b["b"],"body")
    pairs=changes.set_index(["a","b","part"])
    require((t["composition"].alone==t["composition"].combined).all(),"change of action")
    for value in t["composition"].net:
        near(value,0.,"composition")
    for book in t["composition"].book.unique():
        for part in ("R","R1","R2"):
            for k in ("net","fee","gross","buy","sell"):
                near(cash["E_"+book,part][k]-cash["E_REF",part][k],cash[book,part][k],"evening additivity")
    support=t["support"].set_index(["book","part"])
    robust=t["exclusions"]
    require(len(support)==36 and len(robust)==738 and not robust.duplicated(["book","part","excluded"]).any(),"mesh")
    for r in pd.concat([support.reset_index(),robust],ignore_index=True).itertuples():
        ok=(min(r.yes_matched_dates,r.no_matched_dates)>=20 and min(r.yes_matched_tickers,r.no_matched_tickers)>=5)
        require((r.status=="SUPPORTED")==ok,"power")
        require(r.weight<=min(r.yes_matched_n,r.no_matched_n) and r.common<=r.weight,"weights")
        if r.weight:
            ratio=Fraction(int(r.num),int(r.den))
            require(int(r.sign)==(ratio>0)-(ratio<0),"exact sign")
            near(float(ratio),r.contrast,"display")
        else:
            require(pd.isna(r.contrast) and pd.isna(r.sign),"missing sign")
    effects={}
    for k,right in (("A","AQ"),("B","BU"),("C","CW")):
        m=t["moves"]
        path=m[(m.a==k)&(m.b==right)]
        require(set(path.state)=={"LOST","COMMON"},"direct change")
        v=pairs.loc[k,right,"R"]
        eve=pairs.loc["E_"+k,"E_REF","R"]
        lost=path[path.state=="LOST"]
        near(math.fsum(lost.net),v.net,"lost net")
        near(lost.n.sum(),cash[right,"R"]["buy"]-cash[k,"R"]["buy"],"lost count")
        near(v.net+v.fee,v.gross,"cost split")
        info=effects[k]=dict(dropped=int(lost.n.sum()),delta_pp=100*v.net,gross_pp=100*v.gross,
                saved_pp=-100*v.fee,fee_pct=-100*v.fee/v.net,evening_pp=100*eve.net,
                evening_x_pp=100*eve["xs"],evening_k_pp=100*eve.k,evening_gross_pp=100*eve.gross)
        for part in ("R1","R2"):
            s=support.loc[k,part]
            e=support.loc["E_"+k,part]
            require(s.status=="SUPPORTED" and s.sign==e.sign and e.gain_n==0 and not e.replacement,"status")
            near(e.contrast,s.contrast,"selection")
            near(lost.loc[lost.part==part,"n"].sum(),s.no_raw_n,"lost bucket")
            near(s.no_raw_n,e.loss_n,"evening change count")
            q=t["funnel"]
            z=q[(q.book==k)&(q.part==part)]
            near(z.loc[z.reason=="ACCEPT","left_n"].sum(),s.yes_raw_n,"accept")
            near(z.right_n.sum()-z.left_n.sum(),s.no_raw_n,"funnel")
            near(math.fsum(z.left_net)-math.fsum(z.right_net),pairs.loc[k,right,part].net,"funnel net")
            for code,base in ((k,right),("E_"+k,"E_"+right)):
                w=t["stage"]
                r=w[(w.book==code)&(w.part==part)].iloc[0]
                v=pairs.loc[code,base,part]
                for a,b in (("x","xs"),("net","net"),("k","k"),("clean","clean")):
                    near(r[a],v[b],"stage "+a)
                require(bool(r.coverage) and bool(r.positive)==(s.sign>0) and r.money,"gate")
            z=robust[(robust.book==k)&(robust.part==part)]
            require(set(z.excluded)==set(by.t)|set(map(str,range(2015,2019) if part=="R1" else range(2019,2022))),"deletions")
            info[part]=dict(bps=s.contrast*10000,n=int(s.yes_matched_n),other=int(s.no_matched_n),
                min_days=int(min(s.yes_matched_dates,s.no_matched_dates)),
                min_papers=int(min(s.yes_matched_tickers,s.no_matched_tickers)),
                lost_power=int(z.status.ne("SUPPORTED").sum()),flips=z.loc[z.sign!=s.sign,"excluded"].tolist())
    return dict(checks=checks,peak=peak,effects=effects)
