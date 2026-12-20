"""Compare two complete publications before reviewing the synthetic cases."""
from math import log
import pandas as pd
import numpy as np
from source_s603 import ARM
from source01 import NATIVE,COMMON
from fixture_s603 import DAY,MON
from store_s603 import restore,ROLES,require,sha,read,parse_entry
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
            require(row.ticker=="AFLT" and row.vhod==DAY+pd.Timedelta(minutes=1100)
                    and row.vyhod==MON+pd.Timedelta(minutes=610) and row.cena_vhoda==100.
                    and row.cena_vyhoda==102. and abs(row.rezultat-(log(1.02)-.001))<EPS,"oracle money")
    x=books["A"]["primary"]["tables"]["opportunities"]
    f=x.loc[x.state=="READY"]
    require(len(f)==2 and f.iloc[0].j==0 and f.iloc[0].inside==1
            and f.iloc[0].first_q==f.iloc[0].first_z==1 and f.iloc[0].middle_minute==1070
            and f.iloc[1].den==MON and f.iloc[1].ALL,"oracle feature")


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
    require(set(extra[0])==set(extra[1])=={"rights","ranks","panels","support"},"analyses")
    for k in extra[0]:
        pair_frame(extra[0][k],extra[1][k],k,report,k in ("rights","support"))
    compare(*stats,"family",report)
    report["trades"]={p:len(saved[0][p]["primary"]["tables"]["trades"]) for p in ARM[1:]}
    report["opportunities"]=len(extra[0]["rights"])
    dated=extra[0]["support"]
    needed=dated.loc[dated.mandatory]
    require(len(needed)==104,"group mass")
    report.update(insufficient=int((needed.status!="PASS").sum()),dates=int(needed.dates.min()),
                  papers=int(needed.tickers.min()))
    contrast=stats[0]["match"]
    matched=[v["all"][side] for v in contrast.values() for side in ("left","right")]
    require(len(matched)==12,"matching groups")
    report.update(match_bad=sum(not row["enough"] for row in matched),
                  match_dates=min(row["dates"] for row in matched),match_papers=min(row["papers"] for row in matched))
    if kind=="matrix":
        require(not report["insufficient"] and report["dates"]>=20 and report["papers"]>=5,"power")
        require(dated.loc[(dated.control=="ALL")&(dated.group=="blocked_right"),"keys"].min()>0,"lock")
        require(not report["match_bad"],"match power")
        for part in ("R1","R2"):
            for side in ("left","right"):
                cell=contrast["C_"+part]["all"][side]
                require(min(cell["above"],cell["below"])>0,"crossing reasons")
        ranks=extra[0]["ranks"]
        require((ranks.carry!=0).any() and ranks.mark.any(),"carry over year end")
    if kind=="cash":
        require(report["insufficient"]==104 and report["match_bad"]==12 and not sum(report["trades"].values()),"empty")
    return report
