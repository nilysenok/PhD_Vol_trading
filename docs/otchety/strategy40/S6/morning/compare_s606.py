"""Compare two complete publications before reviewing the synthetic cases."""
from math import log
import pandas as pd
import numpy as np
from source_s606 import ARM
from source01 import NATIVE,COMMON
from fixture_s606 import DAY,MON
from store_s606 import restore,ROLES,require,sha,read,parse_entry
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
        if p=="REF":
            require(t.empty,"forbidden oracle trade")
        else:
            require(len(t)==1,"one oracle entry "+p)
            row=t.iloc[0]
            require(row.ticker=="AFLT" and row.vhod==DAY+pd.Timedelta(minutes=700)
                    and row.vyhod==DAY+pd.Timedelta(minutes=1040) and row.cena_vhoda==100.
                    and row.cena_vyhoda==101. and abs(row.rezultat-(log(1.01)-.001))<EPS,"oracle money")
    x=books["A"]["primary"]["tables"]["opportunities"]
    f=x.loc[x.state=="READY"]
    require(len(f)==1 and f.iloc[0].den==DAY and f.iloc[0].A and f.iloc[0].B
            and f.iloc[0].C and f.iloc[0].j==3 and f.iloc[0].k==4 and f.iloc[0].r==5,"oracle feature")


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
    require(set(extra[0])==set(extra[1])=={"rights","ranks","panels","support","holds","charges"},"analyses")
    for k in extra[0]:
        pair_frame(extra[0][k],extra[1][k],k,report,k in ("rights","support","holds"))
    compare(*stats,"family",report)
    report["trades"]={p:len(saved[0][p]["primary"]["tables"]["trades"]) for p in ARM[1:]}
    report["opportunities"]=len(extra[0]["rights"])
    dated=extra[0]["support"]
    require(len(dated)==290 and len(stats[0]["rows"])==124,"conditions")
    report.update(insufficient=int((dated.status!="PASS").sum()),dates=int(dated.dates.min()),
                  papers=int(dated.tickers.min()))
    contrast=stats[0]["match"]
    all_tests=[test for d in contrast.values() for test in d.values()]
    require(len(all_tests)==516,"matching groups")
    report["long"]=stats[0]["long"]
    report["absent"]=sum(v["sign"] is None for v in all_tests)
    report["disagree"]=sum(v["stable"] is False for v in all_tests)
    report["plus"]=sum(v["sign"]==1 for v in all_tests)
    report["stars"]=sum(len(v["money"]) for v in stats[0]["decision"].values())
    require(report["positions"]==493 and report["views"]==29 and report["stars"]==202,"count")
    require(not any(report["long"].values()),"beyond six weekdays")
    if kind=="matrix":
        require(not report["insufficient"] and report["dates"]==51 and report["papers"]==17,"power")
        require(not report["trades"]["REF"] and not report["absent"],"matrix")
        for key,d in contrast.items():
            first=key.endswith(":R1")
            name=key.split(":")[0].replace("E_","")
            counts={"A~Z":5,"A~AD":4,"B~RH":6,"B~BZ":5,"C~CF":5,"C~CU":4}
            dates=68 if first else 51
            for omission,x in d.items():
                years=(4 if first else 3)-int(omission.isdigit())
                papers=17-int(omission!="all" and not omission.isdigit())
                require(x["weight"]==counts[name]*papers*years,"effective mass")
                for tag in ("left","right"):
                    v=x[tag]
                    require(v["enough"] and v["dates"]==17*years and v["papers"]==papers,"matched dates")
    if kind=="cash":
        require(report["insufficient"]==290 and report["absent"]==516
                and not sum(report["trades"].values()),"empty")
    from replay_s606 import replay
    report["sequential"]=replay(saved[1])
    return report
