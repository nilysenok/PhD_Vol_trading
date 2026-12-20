"""One unique synthetic pair. The entry point cannot request or select R."""
from pathlib import Path
import os
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from store_s604 import LIMIT,MODES,save,restore,Budget,packed,ROLES,TEMP,require,sha,read
from c104_artifacts import directory_sync
from screen_s604 import analyze
from c131_budget import checked_bytes

HERE=Path(__file__).resolve().parent


def pins():
    paths = [HERE/name for name in (
        "fixture_s604.py","store_s604.py","source_s604.py","screen_s604.py","wave_s604.py","compare_s604.py",
        "gates_s604.py","matched_s604.py","binary_s604.py","fractions_s604.py",
        "coverage_s604.py","effects_s604.py","events_s604.py","calendar_s604.py","stream_s604.py",
        "../bounce/matched_s603.py","../POWER04.md","../../S5/peer04/REVIEW.md","TIME.md","MATRIX.md","DECISION.md","../CARD04.md","../../S604_REVIEW.md")]
    paths += [HERE.parent/k for k in ("source01.py","parts01.py","screen01.py","units01.py","fixture01.py",
              "compare01.py","store01.py","gates_s6.py","check_s601_02.jsonl")]
    return {p.name:sha(checked_bytes(p.resolve())) for p in paths}


def analysis(budget,kind,role,code,bound):
    folder=budget.root/"review"
    budget.mkdir(folder)
    budget.write(folder/"START.json",packed(dict(role=role,inputs=bound,kind=kind)))
    try:
        views=restore(budget.root,kind,role,code,bound)
        derived,report=analyze(views,role)
        from gates_s604 import decide
        report["decision"]=decide(views,derived["support"],report,role)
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
    label="S604_"+kind+"_"+number
    root=TEMP/label
    root.mkdir()
    directory_sync(TEMP)
    start=time.monotonic()
    with (root/"wave.jsonl").open("xb") as file:
        def emit(event,**fields):
            file.write(packed(dict(event=event,**fields)))
            file.flush()
            os.fsync(file.fileno())
        role=None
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
            from compare_s604 import verify
            emit("PASS",result=verify(root,kind,code,bindings),elapsed=time.monotonic()-start)
        except BaseException as exc:
            emit("ERROR",error=type(exc).__name__,reason=str(exc),trace=traceback.format_exc(),role=role)
            raise
    print(label,sha(checked_bytes(root/"wave.jsonl")))


if __name__=="__main__":
    require(len(sys.argv)==3,"wave_s604.py oracle|matrix|cash NN")
    run(*sys.argv[1:])
