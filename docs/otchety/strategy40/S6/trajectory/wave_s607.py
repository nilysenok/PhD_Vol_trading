"""One unique synthetic pair. The entry point cannot request or select R."""
from pathlib import Path
import os
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),*(str(HERE.parent/name) for name in ("morning","conflict","rotation","bounce","."))]


from store_s607 import LIMIT,MODES,save,restore,Budget,packed,ROLES,TEMP,require,sha,read
from c104_artifacts import directory_sync
from screen_s607 import analyze
from c131_budget import checked_bytes

from rupture import room

RESERVE=3*2**30
DOCUMENTS={
    "../CARD07.md":"aab85a94cf96b2441dda657cca0376e04cd2758d7ff5cee3b020172e1c7f663c",
    "../CONTRAST07.md":"f58caa7fb700b8e15e62a468e047d9557ffe3e3c08ef0d316edd5e8a8f1a741a",
    "../POWER07.md":"9676b49d797c3a29d8a67174897a4db2e02cf80406ebe093c9b828f4f89575ac",
    "../BOUNDS07.md":"4ab2853f32769d10c8fbef58d2c8b2443eb75323887ae4e6e2418c0760f2204d",
    "../../S5/peer607/REVIEW.md":"28845fff09a8f32ee8bc71349b30245cf9702fcdc97c443ffe743b3dde40b13c",
    "../../S607_REVIEW.md":"f6c26723fb36f04d80463ff8f7f48c64b56eb307a6991270d208d37493e50c7e",
    "../DECISION07.md":"c95df658316673545b7590864972157c468f72aecc81c95225105525f75ffde1"}


def pins():
    modules=("balance binary calendar compare coverage events fields fixture fractions gates matched replay "
             "samples screen source store stream wave test_balance test_clock test_screen test_signals test_wave")
    names=[k+"_s607.py" for k in modules.split()]+["conftest.py",*DOCUMENTS]
    names+=["../morning/"+k+"_s606.py" for k in
            "balance coverage duration events fields fractions binary matched source stream calendar".split()]
    names+=["../"+k+".py" for k in "source01 parts01 screen01 units01 fixture01 compare01 store01 gates_s6".split()]
    names+=["../preflight/"+k+".py" for k in "fixture envelope rupture r_inputs".split()]
    result={name:sha(checked_bytes((HERE/name).resolve(strict=True))) for name in names}
    require(len(names)==len(result) and all(result[name]==digest for name,digest in DOCUMENTS.items()),"pins")
    return result


def analysis(budget,kind,role,code,bound):
    folder=budget.root/"review"
    budget.mkdir(folder)
    budget.write(folder/"START.json",packed(dict(role=role,inputs=bound,kind=kind)))
    try:
        views=restore(budget.root,kind,role,code,bound)
        derived,report=analyze(views,role)
        from gates_s607 import decide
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


def run(kind,number,expected):
    require(kind in MODES and number=="01" and len(expected)==64,"synthetic only")
    code=pins()
    require(sha(packed(code))==expected,"unexpected implementation")
    require(room(TEMP)>3*LIMIT+RESERVE+2**20,"initial reserve")
    label="S607_"+kind+"_"+number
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
        emit("START",code=code,kind=kind,history=0,hash=expected,attempt=number)
        bindings={}
        try:
            for role in ROLES:
                path=root/role
                path.mkdir()
                directory_sync(root)
                b=Budget(path,limit=LIMIT,reserve=LIMIT+RESERVE,pending=LIMIT if role=="author" else 0)
                require(tuple(ROLES)==("author","independent") and pins()==code,"order")
                bound=save(b,kind,role,code,emit)
                seal=analysis(b,kind,role,code,bound)
                b.check()
                tree={str(p.relative_to(path)):rec[2] for p,rec in b._tree().items() if rec[2] is not None}
                emit("PUBLISHED",role=role,charged=b.charged,logical=b.logical,entries=len(tree),
                     review=seal,bound=bound,inventory=tree)
                bindings[role]=(bound,seal,tree)
                require(code==pins(),"code changed")
            from compare_s607 import verify
            report=verify(root,kind,code,bindings)
            require(pins()==code and room(root)>=LIMIT+RESERVE,"closing check")
            emit("PASS",result=report,elapsed=time.monotonic()-start,history=0)
        except BaseException as exc:
            emit("ERROR",error=type(exc).__name__,reason=str(exc),trace=traceback.format_exc(),role=role)
            raise
    print(label,sha(checked_bytes(root/"wave.jsonl")))


if __name__=="__main__":
    require(len(sys.argv)==4,"wave_s607.py cash|oracle|matrix 01 SHA256")
    run(*sys.argv[1:])
