"""Compare two complete publications before reviewing the synthetic cases."""
from math import log
import pandas as pd
import numpy as np
from source_s604 import ARM
from source01 import NATIVE,COMMON
from fixture_s604 import DAY,MON
from store_s604 import restore,ROLES,require,sha,read,parse_entry
from c131_compare import CONTROL,CTRL,control_meta,normalized,SCORES
from compare01 import EPS,compare,pair_frame


def compare_books(a,b):
    r=dict(tables=0,rows=0,max_abs=0.,views=0,positions=0)
    for p in ARM:
        for v in a[p]:
            left,right=a[p][v],b[p][v]
            key=p+"/"+v
            for view in (left,right):
                require(SCORES<=set(view["metrics"]),key+"/score")
            compare(left["metrics"],right["metrics"],key+"/metrics",r)
            ctrl=p=="CTRL"
            if ctrl:
                for i,item in enumerate((left,right)):
                    control_meta(item,i,CTRL.index(v),key,r)
                for field in CONTROL-{"internal_rank","transition_journal"}:
                    l,h=[obj["metadata"][field] for obj in (left,right)]
                    if field=="public_aux":
                        l,h=l.copy(),h.copy()
                        for obj in (l,h):
                            if "aux_sekund" in obj:
                                elapsed=obj.pop("aux_sekund")
                                require(type(elapsed) is float and np.isfinite(elapsed) and elapsed>=0,"clock")
                    compare(l,h,key+"/"+field,r,True)
            else:
                compare(left["metadata"],right["metadata"],key+"/metadata",r,True)
            one,two=left["tables"],right["tables"]
            require(set(one)==set(two),key+" tables")
            for name in sorted(one):
                loc=key+"/"+name
                x,y=one[name],two[name]
                if name in ("source_native","source_common"):
                    cols=["ticker",*NATIVE] if name=="source_native" else COMMON
                    x,y=x[cols],y[cols]
                if ctrl or name=="positions":
                    x=normalized(x,name,0,ctrl,one,loc)
                    y=normalized(y,name,1,ctrl,two,loc)
                pair_frame(x,y,loc,r,name not in ("dni","best5_reduced_days","trades",
                                                   "best5_selected","best5_ranking"))
            r["views"]+=1
            r["positions"]+=17
    return r


def oracle(books):
    for p in ARM[1:]:
        data=books[p]["primary"]["tables"]
        t=data["trades"]
        name=p.removeprefix("E_")
        if name in ("REF","ZB"):
            require(t.empty,"forbidden oracle trade")
        else:
            require(len(t)==1,"one oracle entry "+p)
            row=t.iloc[0]
            m,price={"A":(880,102.),"B":(880,102.),"C":(890,97.)}.get(name,(1050,101.))
            require(row.ticker=="AFLT" and row.vhod==DAY+pd.Timedelta(minutes=850)
                    and row.vyhod==DAY+pd.Timedelta(minutes=m) and row.cena_vhoda==99.25
                    and row.cena_vyhoda==price and abs(row.rezultat-(log(price/99.25)-.001))<EPS,"oracle money")
    x=books["A"]["primary"]["tables"]["opportunities"]
    f=x.loc[x.Q]
    require(len(f)==1 and f.iloc[0].k==13 and f.iloc[0].first_w==23
            and f.iloc[0].A and f.iloc[0].B and f.iloc[0].C,"oracle feature")


def neighbour(books):
    ref=books["REF"]["primary"]["tables"]
    origins=ref["events"]
    on=origins.loc[origins.signal_date==DAY]
    night=ref["trades"]
    actual=night.loc[night.vhod==DAY+pd.Timedelta(minutes=1100)]
    require("AFLT" in set(on.ticker) and "ALRS" not in set(on.ticker) and "AFLT" in set(actual.ticker),
            "observed evening eligibility and purchase")
    for p in ("C","HC","E_C","E_HC"):
        data=books[p]["primary"]["tables"]
        days=data["campaigns"]
        sel=days.loc[days.entered.dt.normalize()==DAY].set_index("ticker")
        for t,m in (("AFLT",1060),("ALRS",1070)):
            require(sel.at[t,"sold_at"]==DAY+pd.Timedelta(minutes=m),"same sale after gap")
            require(sel.at[t,"due"]==DAY+pd.Timedelta(minutes=1040 if p.endswith("_C") or p=="C" else 1050),
                    "scheduled exit")
        if p.startswith("E_"):
            d=data["decisions"]
            e=d.loc[d.decision_time==DAY+pd.Timedelta(minutes=1070)]
            require("ALRS" not in set(e.ticker) and e.set_index("ticker").at["AFLT","reason"]=="sold",
                    "evening displacement")


def verify(root,kind,code,bindings):
    saved=[]
    extra=[]
    stats=[]
    for role in ROLES:
        path=root/role
        bound,seal,files=bindings[role]
        actual={str(f.relative_to(path)):sha(read(f)) for f in path.rglob("*") if f.is_file()}
        require(actual==files,"tree changed")
        saved.append(restore(path,kind,role,code,bound))
        if kind=="oracle":
            oracle(saved[-1])
        if kind=="matrix":
            neighbour(saved[-1])
        sub=path/"review"
        manifest=parse_entry(read(sub/"SUCCESS.json",seal))
        require(manifest["inputs"]==bound and manifest["role"]==role and manifest["kind"]==kind,"review inputs")
        result={}
        for name,obj in manifest["files"].items():
            file=sub/(name+".parquet")
            read(file,obj["sha"])
            result[name]=pd.read_parquet(file)
            require(len(result[name])==obj["rows"],"review row count")
        extra.append(result)
        stats.append(parse_entry(read(sub/"family.json",manifest["family"])))
    report=compare_books(*saved)
    require(set(extra[0])==set(extra[1])=={"rights","ranks","panels","support","effects"},"analyses")
    for k in extra[0]:
        pair_frame(extra[0][k],extra[1][k],k,report,k in ("rights","support"))
    compare(*stats,"family",report)
    report["trades"]={p:len(saved[0][p]["primary"]["tables"]["trades"]) for p in ARM[1:]}
    report["opportunities"]=len(extra[0]["rights"])
    dated=extra[0]["support"]
    require(len(dated)==192,"group mass")
    report.update(insufficient=int((dated.status!="PASS").sum()),dates=int(dated.dates.min()),
                  papers=int(dated.tickers.min()),over6=sum(stats[0]["long"].values()))
    if kind=="matrix":
        require(not report["insufficient"] and report["dates"]>=20 and report["papers"]>=5,"power")
        ranks=extra[0]["ranks"]
        require((ranks.carry!=0).any() and ranks.mark.any(),"carry over year end")
        rights=extra[0]["rights"]
        require(len(rights[["A","B","C"]].drop_duplicates())==8 and
                (rights.E_C&~rights.select_E_C).any(),"concurrence")
    if kind=="cash":
        require(report["insufficient"]==192 and not sum(report["trades"].values()),"empty")
    return report
