"""One read-only audit of three sealed synthetic pairs, never invoking strategy callbacks."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from io import BytesIO
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

from wave_s607 import pins,sha,read,require,ROLES,TEMP,checked_bytes,packed,LIMIT
from store_s607 import IDS,parse_entry
from source_s607 import SYMBOLS,SCHEMAS,NAMES,STEP,index,execute
from samples_s607 import NUMBER
from gates_s607 import mandatory
from coverage_s607 import MATCHES,PARTS

HERE=Path(__file__).resolve().parent
CASES=("cash_01","oracle_01","matrix_01")
METHOD="b7b784981fdfb0fcf7abe9fe5930568e85804449d592b75ff44b73ac7f7fc24b"


def source(case,digest,seen,identifiers):
    require(case in CASES and re.fullmatch("[0-9a-f]{64}",digest),"synthetic root")
    root=TEMP/("S607_"+case)
    require(root.resolve(strict=True)==root,"linked root")
    rows=[parse_entry(x) for x in read(root/"wave.jsonl",digest).splitlines()]
    require(rows[0]==dict(event="START",history=0,kind=case.split("_")[0],code=pins(),hash=METHOD,
                          attempt="01"),"start")
    require([r["event"] for r in rows]==["START"]+(["CALL"]*26+["PUBLISHED"])*2+["PASS"]
            and rows[-1]["history"]==0,"sequence")
    for j,role in enumerate(ROLES):
        calls=rows[1+27*j:28+27*j]
        require(len(calls)==27 and all(c["role"]==role for c in calls),"role order")
        data=calls[-1]
        directory=root/role
        require(directory.resolve(strict=True)==directory,"role root")
        actual={}
        logical=0
        for path in directory.rglob("*"):
            require(not path.is_symlink(),"linked path")
            if path.is_file():
                stat=path.stat()
                key=(stat.st_dev,stat.st_ino)
                require(stat.st_nlink==1 and key not in seen,"shared artifact")
                seen.add(key)
                actual[str(path.relative_to(directory))]=sha(checked_bytes(path))
                logical+=stat.st_size
        require(len(actual)==data["entries"]==611 and actual==data["inventory"],"inventory")
        require(data["charged"]<=LIMIT and 0<data["logical"]==logical,"budget")
        csv=read(directory/"attempts.csv",actual["attempts.csv"]).splitlines(True)
        trace=read(directory/"selected/lifecycle.jsonl",actual["selected/lifecycle.jsonl"])
        stages=[parse_entry(x) for x in trace.splitlines()]
        require(len(csv)==27 and [r["status"] for r in stages]==["RUN_START"]+
                ["START","SUCCESS"]*26+["RUN_SUCCESS"],"lifecycle")
        for i,k in enumerate(IDS):
            c=calls[i]
            token=c["start"]["attempt_id"]
            require(token not in identifiers and re.fullmatch("[0-9a-f]{32}",token),"attempt reuse")
            identifiers.add(token)
            require(c["registry"]==sha(b"".join(csv[:i+2])) and c["start"]["name"]==k and
                    c["start"]==stages[2*i+1] and token.encode() in csv[i+1],"attempt order")
        paths={s["name"].split(":")[1]:"selected/id_"+s["name"].encode().hex()+"_"+
               s["attempt_id"]+"/primary/" for s in stages[1:-1:2]}
        yield role,directory,actual,paths,rows[-1]["result"]


def check_rights(f,case):
    require(len(f)==31042 and f.source_id.is_unique and not f.REF.any(),"scope")
    require(f.Q.equals((f.state=="READY")&(f.C14>f.H2)) and (f["at"]==f.den+75*STEP).all(),"domain")
    require(f.A.equals(f.AU&f.AL) and f.A.equals(f.AP&f.straddle2),"nested A")
    require((~f.A|f.AS).all() and (~f.AS|f.AU|f.AL).all(),"width")
    require(f.B.equals(f.BH&f.BL) and (~f.B|(f.C14>f.H1)).all(),"high")
    require(f.C.equals(f.CO&f.CH) and (~f.C|~f.AP|f.A).all(),"switch")
    require((~(f.CO&~f.C)|f.p2.le(2)).all(),"persistence")
    for p in NAMES[1:]:
        require(f["free_"+p].all() and all(f[p].equals(f[s+p]) for s in ("clean_","fill_","select_")),
                "prompt")
    if case=="matrix_01":
        active=f[f.Q]
        require(len(active)==119*17 and set(active.den)==set(NUMBER),"panel")
        require(active.ticker.nunique()==17 and active.groupby("den").ticker.nunique().eq(17).all(),"names")
        for t,g in active.groupby("ticker"):
            for _,year in g.groupby(g.den.dt.year):
                require([int(year[k].sum()) for k in "ABC"]==[10,10,9],"policies")
                require(len(year)==17 and len(set(zip(year.A,year.B,year.C)))==8,"combos")
            for r in g.itertuples():
                idx=(SYMBOLS.index(t)+NUMBER[r.den])%17+1
                require(r.A==(idx not in (1,2,3,4,9,10,11)) and
                        r.B==(idx not in (1,2,5,6,12,13,14)) and
                        r.C==(idx not in (1,3,5,7,10,11,15,16)),"manual witness")


def clocks(table,paths,f):
    # Only the two queue implementations are evaluated. There is no scoring, new order ID or publication.
    base=table(paths["Q"]+"positions")
    contexts={t:{"bars":b.reset_index(drop=True)} for t,b in base.groupby("ticker")}
    require(set(contexts)==set(SYMBOLS),"universe")
    stamp=time.perf_counter()
    idx=index("independent",contexts)
    result=dict(index=time.perf_counter()-stamp,full=0.,sparse=0.,bars=len(base),
                kept=sum(len(c.kept) for c in idx.values()),paths=0,decisions=0)
    for i,p in enumerate(NAMES[1:]):
        prefix=paths[p]
        events=table(prefix+"events")
        saved={key:table(prefix+key) for key in SCHEMAS}
        signals=saved["decisions"]
        require(signals.source_id.tolist()==f.loc[f[p],"source_id"].tolist() and signals.selected.all()
                and signals.action.eq("DAY").all() and
                signals.decision_time.tolist()==f.loc[f[p],"at"].tolist(),"decisions")
        positions=table(prefix+"positions")
        for mode in (("full","sparse") if i%2 else ("sparse","full")):
            stamp=time.perf_counter()
            vectors,bundle=execute("independent",contexts,events,idx if mode=="sparse" else None)
            result[mode]+=time.perf_counter()-stamp
            for key,stored in saved.items():
                pd.testing.assert_frame_equal(stored,bundle[key],check_dtype=False,check_exact=True)
            for ticker,part in positions.groupby("ticker"):
                np.testing.assert_array_equal(part.position.to_numpy(),vectors[ticker])
        result["paths"]+=1
        result["decisions"]+=len(signals)
    return result


def estimate(cells,report,tally):
    mass=0
    amounts=[[Q() for _ in range(6)] for i in range(2)]
    for sides in cells.values():
        w=min(map(len,sides))
        mass+=w
        if w:
            for i,group in enumerate(sides):
                for j,col in enumerate(zip(*group)):
                    amounts[i][j]+=w*sum(col)/len(col)
    require(mass==report["weight"],"D weight")
    for axis,offset in (("net",0),("move",3)):
        flags=[]
        row=report[axis]
        for j,k in enumerate(("original","fresh","exact"),offset):
            rec=row[k]
            pos,neg=amounts[0][j],amounts[1][j]
            require(rec["sums"]==[str(pos),str(neg)],"D numerators")
            if not mass:
                require(all(rec[key] is None for key in ("m1","m2","sign","D")),"missing D")
                continue
            delta=(pos-neg)*10000/mass
            sign=(delta>0)-(delta<0)
            flags.append(sign)
            require(rec["sign"]==sign and rec["D"]==float(delta) and rec["m1"]==float(pos*10000/mass)
                    and rec["m2"]==float(neg*10000/mass),"D arithmetic")
        require(row["sign"]==(flags[0] if mass else None) and
                row["stable"]==(len(set(flags))==1 if mass else None),"stability")
        label={None:"absent",1:"plus",-1:"minus",0:"zero"}[row["sign"]]
        tally[axis][label]+=1
        tally[axis]["disagree"]+=int(row["stable"] is False)


def audit(directory,inventory,paths,info,case):
    def raw(key):
        return read(directory/key,inventory[key])
    def table(key):
        return pd.read_parquet(BytesIO(raw(key+".parquet")))
    f=table("review/rights")
    check_rights(f,case)
    t=table("review/charges")
    groups=table("review/support")
    family=parse_entry(raw("review/family.json"))
    require(len(groups)==242 and set(zip(groups.center,groups.control,groups.part,groups.group))
            ==mandatory(),"support inventory")
    require(len(family["rows"])==100 and len(family["match"])==24,"contrasts")
    require(sum(len(r["money"]) for r in family["decision"].values())==202,"gates")
    rights={(r.ticker,r.den):r for r in f[f.Q].itertuples()}
    values=defaultdict(list)
    for x in t.itertuples():
        d=x.entry.normalize()
        require(x.entry==d+76*STEP and x.last==d+104*STEP and x.fees==.001 and not x.dividends,"timely")
        r=rights[x.ticker,d]
        require(getattr(r,"fill_"+x.path) and getattr(r,"clean_"+x.path),"purchase")
        require(abs(Q(x.move_exact)-Q(x.exact)-Q(.001))<2e-12,"fee")
        values[x.path,x.part].append((r,(Q(x.original),Q(x.fresh),Q(x.exact),
                                         Q(x.move),Q(x.move_fresh),Q(x.move_exact))))
    counts={tag:Counter() for tag in ("move","net")}
    for a,b in MATCHES:
        for part,years in PARTS.items():
            tests=family["match"][f"{a}~{b}:{part}"]
            require(set(tests)=={"all",*SYMBOLS,*map(str,years)},"exclusions")
            for omit,report in tests.items():
                cells=defaultdict(lambda:[[],[]])
                for r,charges in values[b,part]:
                    if omit in (r.ticker,str(r.den.year)):
                        continue
                    cell=(2*Q(r.C13)>Q(r.H2)+Q(r.L2),2*Q(r.C14)>3*Q(r.H2)-Q(r.L2))
                    cells[r.ticker,cell][int(not getattr(r,a))].append(charges)
                estimate(cells,report,counts)
    for axis,rec in counts.items():
        require(sum(rec.values())-rec["disagree"]==516 and
                all(rec[name]==n for name,n in info[axis].items()),"sign counts")
    require(len(t)==sum(info["trades"].values()),"trade count")
    result=dict(trades=len(t),net=dict(counts["net"]),move=dict(counts["move"]),distinct=0,spread=0.)
    if len(t):
        span=t.groupby(["ticker","entry","last"])["original"].agg(["min","max"])
        result.update(distinct=len(span),spread=float((span["max"]-span["min"]).max()))
    return result,clocks(table,paths,f)


def run(waves):
    require(len(waves)==len(set(waves))==3 and all(re.fullmatch("[a-f0-9]{64}",x) for x in waves),"pins")
    scripts=sha(checked_bytes(Path(__file__).resolve()))
    seen,ids=set(),set()
    with (HERE/"pair_audit01.jsonl").open("xb") as file:
        def mark(status,**data):
            file.write(packed(dict(event=status,calls=0,**data)))
            file.flush()
            os.fsync(file.fileno())
        mark("START",waves=dict(zip(CASES,waves)),script=scripts,method=METHOD)
        try:
            require(sha(packed(pins()))==METHOD,"method")
            for case,h in zip(CASES,waves):
                results,times=[],{}
                for role,directory,inventory,paths,info in source(case,h,seen,ids):
                    result,times[role]=audit(directory,inventory,paths,info,case)
                    results.append(result)
                require(len(results)==2 and results[0]==results[1],"role fingerprints")
                mark("VERIFIED",case=case,decisions=times,**results[0])
            require(len(ids)==156 and len(seen)==3666,"attempts and files")
            mark("PASS",ids=156,files=3666)
        except BaseException as e:
            mark("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    run(sys.argv[1:])
