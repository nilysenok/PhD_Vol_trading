"""One unique synthetic pair. The entry point cannot request or select R."""
from pathlib import Path
import os
import sys
import time
import traceback
import tempfile

from store01 import LIMIT,MODES,save,restore,Budget,packed,ROLES,TEMP,require,sha,read
from c104_artifacts import directory_sync
from parts01 import reconcile
from screen01 import NAMES,family,support
from c131_budget import checked_bytes
import pandas as pd

HERE=Path(__file__).resolve().parent


def pins():
    paths=sorted(HERE.glob("*01.py")) + [HERE/name for name in (
        "BASIS01.md","CARD01.md","DECISION01.md","CONDITIONAL01.md","SCREEN01.md",
        "ORACLE01.md","../S6_CONDITIONAL_REVIEW.md")]
    return {p.name:sha(checked_bytes(p.resolve())) for p in paths}


def analyze(books,role):
    paths={p:books[p]["primary"]["tables"] for p in NAMES}
    f=paths["N"]["opportunities"].copy()
    f["REF"]=True
    f=f.loc[pd.to_datetime(f.den)>=pd.Timestamp("2015-01-01")].reset_index(drop=True)
    f["den"]=pd.to_datetime(f.den)
    panels={}
    ranks=[]
    for p,item in paths.items():
        labels=item["orders"]
        filled=set(labels.loc[labels.status=="filled","source_id"])
        require(filled<=set(f.source_id),"trades without opportunity")
        f["fill_"+p]=f.source_id.isin(filled)
        require(len(filled)==len(item["trades"]),"trade count")
        panels[p],rank=reconcile(item,role)
        ranks.append(rank.assign(path=p))
    return dict(rights=f,ranks=pd.concat([x for x in ranks if len(x)] or ranks[:1],ignore_index=True),
                panels=pd.concat([x.assign(path=p) for p,x in panels.items()],ignore_index=True),
                support=pd.DataFrame(support(f,role))),family(panels,role)


def analysis(budget,kind,role,code,bound):
    folder=budget.root/"review"
    budget.mkdir(folder)
    budget.write(folder/"START.json",packed(dict(role=role,inputs=bound,kind=kind)))
    try:
        views=restore(budget.root,kind,role,code,bound)
        derived,report=analyze(views,role)
        files={}
        for name,tab in derived.items():
            raw=tab.to_parquet(index=False,engine="pyarrow",compression="zstd")
            files[name]=dict(rows=len(tab),sha=budget.write(folder/(name+".parquet"),raw))
        seal=budget.write(folder/"family.json",packed(report))
        manifest=dict(role=role,inputs=bound,files=files,family=seal,kind=kind)
        return budget.write(folder/"SUCCESS.json",packed(manifest))
    except BaseException as e:
        if not budget.stopped:
            budget.write(folder/"ERROR.json",packed(dict(error=type(e).__name__,reason=str(e))))
        raise


def run(kind,number):
    require(kind in MODES and len(number)==2 and number.isascii() and number.isdecimal(),"synthetic only")
    label="S601_"+kind+"_"+number
    root=TEMP/label
    root.mkdir()
    directory_sync(TEMP)
    start=time.monotonic()
    with (root/"wave.jsonl").open("xb") as file:
        def emit(event,**fields):
            file.write(packed(dict(event=event,**fields)))
            file.flush()
            os.fsync(file.fileno())
        code=pins()
        emit("START",code=code,kind=kind,history=0)
        bindings={}
        try:
            for role in ROLES:
                path=root/role
                path.mkdir()
                directory_sync(root)
                b=Budget(path,limit=LIMIT,reserve=LIMIT,pending=LIMIT if role=="author" else 0)
                bound=save(b,kind,role,code,emit)
                seal=analysis(b,kind,role,code,bound)
                b.check()
                tree={str(p.relative_to(path)):rec[2] for p,rec in b._tree().items() if rec[2] is not None}
                emit("PUBLISHED",role=role,charged=b.charged,logical=b.logical,entries=len(tree),
                     review=seal,bound=bound,inventory=tree)
                bindings[role]=(bound,seal,tree)
                require(code==pins(),"code changed")
            from compare01 import verify
            emit("PASS",result=verify(root,kind,code,bindings),elapsed=time.monotonic()-start)
        except BaseException as exc:
            emit("ERROR",error=type(exc).__name__,reason=str(exc),trace=traceback.format_exc(),role=role)
            raise
    print(label,sha(checked_bytes(root/"wave.jsonl")))


if __name__=="__main__":
    require(len(sys.argv)==3,"wave01.py oracle|edge|cash NN")
    run(*sys.argv[1:])
