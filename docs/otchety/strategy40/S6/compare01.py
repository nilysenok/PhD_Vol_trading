"""Cross-check only two completed synthetic role trees. No trading calls."""
from math import isclose,log
import numpy as np
import pandas as pd
from source01 import ARM,NATIVE,COMMON
from fixture01 import DAY,MON
from store01 import restore,ROLES,require,sha,read,parse_entry
from c131_compare import CONTROL,CTRL,control_meta,normalized,SCORES

EPS=1.e-12
RTOL=1.e-10


def compare(x,y,key,r,exact=False):
    if isinstance(x,dict):
        require(isinstance(y,dict) and set(x)==set(y),key+"/members")
        for k in x:
            compare(x[k],y[k],key+"/"+str(k),r,exact)
    elif isinstance(x,(tuple,list)):
        require(isinstance(y,type(x)) and len(x)==len(y),key+"/list")
        for i,(l,v) in enumerate(zip(x,y)):
            compare(l,v,key+"/"+str(i),r,exact)
    elif not exact and type(x)==type(y)==float:
        if np.isnan(x) and np.isnan(y) and ("/metrics/years/" in key or key.endswith(("/metrics/kurtosis","/metrics/skos"))):
            r["undefined_metrics"]=r.get("undefined_metrics",0)+1
            return
        require(isclose(x,y,abs_tol=EPS,rel_tol=RTOL) and np.sign(x)==np.sign(y),key)
        r["max_abs"]=max(r["max_abs"],abs(x-y))
    else:
        require(type(x)==type(y) and x==y,key)


def pair_frame(a,b,k,r,exact=False):
    require(a.columns.is_unique and b.columns.is_unique and set(a)==set(b) and len(a)==len(b),k+" columns")
    for col in a:
        x=a[col].reset_index(drop=True)
        y=b[col].reset_index(drop=True)
        require(x.isna().equals(y.isna()),k+"/"+col+" null")
        if not len(a) or x.isna().all():
            continue
        if not exact and x.dtype.kind=="f" and y.dtype.kind=="f":
            left,right=x.dropna().to_numpy(),y.dropna().to_numpy()
            delta=np.abs(left-right)
            require(np.isfinite(delta).all() and (np.sign(left)==np.sign(right)).all() and
                    (delta<=EPS+RTOL*np.maximum(abs(left),abs(right))).all(),k+"/"+col+" money")
            r["max_abs"]=max(r["max_abs"],float(delta.max(initial=0.)))
        else:
            require(x.dtype.kind==y.dtype.kind and x.dropna().tolist()==y.dropna().tolist(),k+"/"+col+" exact")
    r["tables"]+=1
    r["rows"]+=len(a)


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
        if p in ("RA","A"):
            require(t.empty,"forbidden oracle trade")
        else:
            require(len(t)==1,"one oracle entry "+p)
            row=t.iloc[0]
            require(row.ticker=="AFLT" and row.vhod==DAY+pd.Timedelta(minutes=1100)
                    and row.vyhod==MON+pd.Timedelta(minutes=610) and row.cena_vhoda==100.
                    and row.cena_vyhoda==102. and abs(row.rezultat-(log(1.02)-.001))<EPS,"oracle money")
    f=books["N"]["primary"]["tables"]["opportunities"]
    require(len(f)==1 and f.iloc[0].D==10 and abs(f.iloc[0].L-328/3)<EPS,"oracle feature")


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
    return report
