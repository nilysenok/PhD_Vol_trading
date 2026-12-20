"""One role per publication. Compare only after both trees are sealed."""
import os
from pathlib import Path
import resource
import time
import traceback
import pandas as pd

from session_s607 import (ARM,IDS,Ledger,Publication,restore,ROLES,TEMP,require,sha,read,parse_entry,
                        CAP,OTHER,LIMIT,checked_bytes,packed,HERE)
from source_s607 import Callbacks
from screen_s607 import analyze
from compare_s607 import compare_books,compare,pair_frame
from gates_s607 import decide
from units01 import verify_selected
from bridge import reference_check,ALL
from admission import probe,COORD,AUX_PINS
from r_inputs import DIAP,PINS,signed,nominal,selected,assemble,bars_panel,fingerprints,recover_inputs
from c131_generated import _descriptors
from c104_artifacts import directory_sync
from c110_stage import control_descriptors
from forecast import journal,META
from rupture import room
from reconcile import check_tree


def generated(kind):
    require(kind in ("cash","positive"),"generated domain")
    proof=HERE.parent/"preflight/check02.jsonl"
    log=list(map(parse_entry,signed(proof,"11d3257e96de1b1ad78438f28cb04b6779a0a02ad65638e7af9ec5b2227944c3").splitlines()))
    name="check02-"+kind+".jsonl"
    digest,=[e["digest"] for e in log if e.get("name")==name]
    rows=list(map(parse_entry,signed(proof.parent/name,digest).splitlines()))
    key,=[e["root"] for e in rows if e["event"]=="FIXTURES"]
    base=Path(key)/"generated"
    require(base.resolve(strict=True)==base and base.parent.parent==TEMP and base.parent.name.startswith("bridge-")
            and rows[0]["kind"]==kind and rows[-1]["event"]=="PASS","fixture path")
    pins={e["role"]:e["pins"] for e in rows if e["event"]=="SETUP_DONE"}
    aux=[sha(checked_bytes(base/"1734"/k)) for k in ("inputs.json","selected/manifest.json")]
    require(set(pins)==set(ROLES) and all(tuple(pins[r])!=tuple(PINS[r]) for r in ROLES)
            and tuple(aux)!=tuple(AUX_PINS),"fixture identity")
    return base,pins,aux


def recover(session,kind,role,grant):
    require(session.kind==kind and session.role==role and not session.closed and not session.starts
            and session.meta["authority"]==grant and grant["synthetic"] is (kind!="R"),"BOOT context")
    start=parse_entry(checked_bytes(session.boot))
    require(start["status"]=="START" and start["attempt_id"]=="BOOT" and start["role"]==role
            and start["provenance_sha256"]==session.h and start["run_id"]==session.uid,"BOOT record")
    session.b.check()
    if kind!="R":
        base,pins,aux=generated(kind)
        return recover_inputs(base,role,pins[role],aux),_descriptors()
    from admission_s607 import recheck
    recheck(session.b.root,grant)
    legacy=DIAP/"data/run"/f"diap_c118_{role}_01"/"selected"
    data=selected(DIAP/"data/run/diap_s5_1734_R_independent_01",AUX_PINS)
    steps,proof,seal=nominal(legacy,role,PINS[role],data["rate"])
    descriptors=control_descriptors()
    require(descriptors==proof["control_descriptors"]==_descriptors(),"CTRL descriptors")
    raw=bars_panel(DIAP/"moex_discovery/data/final_v6/candles_10m/stocks")
    views=assemble(raw,data,steps)
    fx=fingerprints(views)
    require(all(proof[k]==v for k,v in fx.items()),"input mismatch")
    return (views,fx,seal),descriptors


def dispatch(session,kind,role,grant,emit):
    (views,inputs,seal),desc=recover(session,kind,role,grant)
    units=verify_selected(views[3])
    session.sources(views,desc,dict(inputs=inputs,units=units,seal=seal))
    require(not any(k.startswith("source/") for k in session.b.due),"missing sources")
    calls=Callbacks(role,views,desc)
    for p in ARM:
        session.invoke(p,calls,emit)
    require(fingerprints(views)==inputs and len(session.b.due)==6,"source mutation or missing data")
    session.finish()


def review(session,grant):
    b,role,kind=session.b,session.role,session.kind
    folder=b.root/"review"
    b.mkdir(folder)
    tag=dict(role=role,kind=kind,inputs=session.bound)
    b.write(folder/"START.json",packed(tag))
    try:
        books=restore(b.root,kind,role,grant,session.bound)
        tables,report=analyze(books,role)
        report["decision"]=decide(books,tables["support"],report,role)
        files={}
        for name,frame in tables.items():
            b.settle("review","",name,len(frame))
            blob=frame.to_parquet(index=False,engine="pyarrow",compression="zstd",compression_level=5)
            files[name]=dict(rows=len(frame),sha=b.write(folder/(name+".parquet"),blob))
        seal=b.write(folder/"family.json",packed(report))
        require(not b.due,"incomplete publication")
        return b.write(folder/"SUCCESS.json",packed(dict(**tag,files=files,family=seal)))
    except BaseException as e:
        if not b.stopped:
            b.write(folder/"ERROR.json",packed(dict(error=type(e).__name__,reason=str(e))))
        raise


def publish(out,kind,role,grant):
    require(kind in ("R","cash","positive") and role in ROLES and out.parent==TEMP
            and out.resolve()==out and not os.path.lexists(out),"fresh wave")
    if kind=="R":
        from admission_s607 import prepare
        expected,token=prepare(role,grant["approval"]["attempt"],HERE/grant["proof"])
        require(expected==out and packed(token)==packed(grant),"authorization mismatch")
    cap=CAP if kind=="R" else LIMIT
    require(room(TEMP)>OTHER+(3 if role=="author" else 2)*cap+10*META,"reserve")
    now=time.monotonic()
    out.mkdir()
    directory_sync(TEMP)
    with (out/"run.jsonl").open("xb") as f:
        emit=journal(f)
        emit("START",kind=kind,role=role,grant=grant)
        directory_sync(out)
        s=b=None
        try:
            root=out/role
            root.mkdir()
            directory_sync(out)
            b=Ledger(root,role,kind)
            probe(b)
            s=Publication(b,role,kind,grant)
            emit("BOOT",role=role,run=s.uid,digest=sha(checked_bytes(s.boot)))
            def guard(event,**fields):
                if kind=="R":
                    from admission_s607 import recheck
                    recheck(root,grant)
                b.check()
                emit(event,**fields)
            dispatch(s,kind,role,grant,guard)
            proof=review(s,grant)
            files={str(p.relative_to(root)):x[2] for p,x in b._tree().items() if x[2] is not None}
            guard("PUBLISHED",role=role,inventory=files,bound=s.bound,review=proof,
                  charged=b.charged,logical=b.logical,observed=b.observed)
            emit("SUCCESS",role=role,elapsed=time.monotonic()-now,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            try:
                if s and not s.closed:
                    s.aborted(e)
            finally:
                emit("INTERRUPTED" if isinstance(e,(KeyboardInterrupt,SystemExit)) else "ERROR",
                     role=role,charged=b.charged if b else 0,error=repr(e),trace=traceback.format_exc()[-1200:])
            raise
    return sha(checked_bytes(out/"run.jsonl"))


def receipt(out,role,kind,grant):
    raw=checked_bytes(out/"run.jsonl")
    log=list(map(parse_entry,raw.splitlines()))
    require([e["event"] for e in log]==["START","BOOT"]+["CALL" ]*len(IDS)+["PUBLISHED","SUCCESS"]
            and all(e["role"]==role for e in log) and log[0]["grant"]==grant and log[0]["kind"]==kind,
            "publication order")
    item=log[-2]
    require(len(item["inventory"])==613 and item["charged"]<=(CAP if kind=="R" else LIMIT),"volume")
    starts=[e["start"] for e in log[2:-2]]
    require(tuple(s["name"] for s in starts)==IDS and all(s["inputs"]==item["bound"] and
            s["role"]==role and s["status"]=="START" and s["run_id"]==log[1]["run"] for s in starts)
            and len({s["attempt_id"] for s in starts} )==len(IDS)==26,"START list")
    from session_s607 import account
    for i,e in enumerate(log[2:-2],1):
        require(e["registry"]==sha(account(starts[:i],kind)),"CSV prefix")
    root=out/role
    require(item["inventory"]["attempts.csv"]==sha(read(root/"attempts.csv"))==log[-3]["registry"]
            and sha(read(root/"boot.jsonl").splitlines(keepends=True)[0])==log[1]["digest"],"prefix binding")
    return sha(raw),item,{s["attempt_id"] for s in starts}


def compare_pair(kind,publications,emit):
    from io import BytesIO
    require(kind in ("R","cash","positive"),"comparison mode")
    if kind=="R":
        from admission_s607 import pair_permit
        auth=publications["author"][1]
        spec,_,bound=pair_permit(auth["approval"]["attempt"],HERE/auth["proof"])
        require(publications==bound,"pair binding")
    saved,extra,stats=[],[],[]
    seen=set()
    ids=set()
    digests=[]
    for role in ROLES:
        out,grant,pin=publications[role]
        digest,item,starts=receipt(out,role,kind,grant)
        require(not ids.intersection(starts) and pin==digest,"attempt or pin")
        ids.update(starts)
        base=out/role
        files=check_tree(base,item["inventory"])
        require(not files.intersection(seen),"linked trees")
        seen.update(files)
        emit("VERIFIED",role=role,files=len(files),pin=pin,charged=item["charged"])
        saved.append(restore(base,kind,role,grant,item["bound"]))
        sources=parse_entry(read(base/"selected/inputs.json",item["bound"]))
        digests.append((sources["evidence"]["inputs"],sources["evidence"]["units"],sources["files"]))
        sub=base/"review"
        manifest=parse_entry(read(sub/"SUCCESS.json",item["review"]))
        require(manifest["inputs"]==item["bound"] and manifest["role"]==role and manifest["kind"]==kind,
                "review inputs")
        result={}
        require(set(manifest["files"])=={"rights","ranks","panels","support","holds","charges"},"analyses")
        for name,rec in manifest["files"].items():
            result[name]=pd.read_parquet(BytesIO(read(sub/(name+".parquet"),rec["sha"])))
            require(len(result[name])==rec["rows"],"review row count")
        extra.append(result)
        stats.append(parse_entry(read(sub/"family.json",manifest["family"])))
    require(digests[0]==digests[1],"role market mismatch")
    for role,books in zip(ROLES,saved):
        if kind=="R":
            path=DIAP/"data/run"/f"diap_c118_{role}_01"/"selected"
            pins=PINS
        else:
            base,pins,_=generated(kind)
            path=base/role
        summary=reference_check({ALL[1]:books["REF"]},path,role,pins[role],_descriptors())
        emit("REFERENCE",role=role,**summary)
    report=compare_books(*saved)
    for k in extra[0]:
        pair_frame(extra[0][k],extra[1][k],k,report,k in ("rights","support","holds"))
    compare(*stats,"family",report)
    report["trades"]={p:len(saved[0][p]["primary"]["tables"]["trades"]) for p in ARM[1:]}
    report["opportunities"]=len(extra[0]["rights"])
    require((report["tables"],report["views"],report["positions"])==(538,29,493),"books")
    groups=extra[0]["support"]
    require(len(groups)==242 and len(ids)==52 and len(stats[0]["rows"])==100,"group mass")
    report.update(insufficient=int((groups.status!="PASS").sum()),dates=int(groups.dates.min()),
                  papers=int(groups.tickers.min()),long=stats[0]["long"])
    matches=stats[0]["match"]
    require(len(matches)==24 and sum(map(len,matches.values()))==516,"matched controls")
    rows=[row for value in matches.values() for row in value.values()]
    report.update(sign_totals(matches,rows))
    require(sum(len(x["money"]) for x in stats[0]["decision"].values())==202,"decision count")
    require(report["opportunities"]==31042,"calendar size")
    if kind=="R":
        n=spec["before"]["N"]
        corrections={}
        for name,grid in stats[0]["grids"].items():
            corrections[name]={key:min(grid["L"],n*row["n"]) for key,row in grid["rows"].items()}
        emit("COUNTS",before=spec["before"],corrections=corrections,
             denominator={"B7":128,"B4":16},units=digests[0][1])
    emit("MATCH",report=report,decision=stats[0]["decision"],calls=0)

def sign_totals(matches,rows):
    """Match both components and the three exact signs independently, including missing estimates."""
    from fractions import Fraction
    out={}
    for axis in ("move","net"):
        absent=empty=unstable=0
        for tests in matches.values():
            absent+=int(tests["all"][axis]["sign"] is None)
        for rec in rows:
            measure=rec[axis]
            signs=[]
            for key in ("original","fresh","exact"):
                item=measure[key]
                sign=item["sign"]
                w=rec["weight"]
                require(type(w) is int and w>=0,"cell mass")
                left,right=map(Fraction,item["sums"])
                if not w:
                    require(not left and not right and sign is None and
                            all(item[k] is None for k in ("m1","m2","D")),"zero mass")
                else:
                    require(type(sign) is int and sign==(left>right)-(left<right),"sign")
                    require([item[k] for k in ("m1","m2","D")]==
                            [float(x*10000/w) for x in (left,right,left-right)],"printed D")
                signs.append(sign)
            flag=len(set(signs))==1 if rec["weight"] else None
            require(measure["stable"] is flag and type(measure["sign"]) is type(signs[0]) and
                    measure["sign"]==signs[0],"stability")
            empty+=int(not rec["weight"])
            unstable+=int(flag is False)
        out[axis]=dict(absent=absent,empty=empty,unstable=unstable)
    require(all(out["move"][k]==out["net"][k] for k in ("absent","empty")),"component support")
    return out
