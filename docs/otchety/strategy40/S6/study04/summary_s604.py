"""Descriptive tables after role agreement. No policy selection or trade simulation."""
import time
from pathlib import Path
from math import fsum
import numpy as np
from publish_s604 import (HERE,ROLES,PLAN,KEYS,PATHS,TEMP,OUTPUT,write,journal,table,read,sha,
                        parse_entry,checked_bytes,require,directory_sync,receipt,results,room,GIB,pd)
from measure_s604 import select,location
from period_s604 import subgroups
from coverage_s604 import PAIRS
from sessions_s604 import calendar,exchanges
from pair_audit_s604 import WAVES
from process_s604 import describe

FOLDER=TEMP/"S604_report_01"
METRICS="sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct mera without_best5 vhodov ekspoziciya_pct"


def decompose(panels,ranks,family,executions):
    ends={(r.path,r.i,r.entry):r.exit if pd.notna(r.exit) else None
          for r in executions.loc[executions.entry.notna()].itertuples()}
    totals=[]
    details=[]
    for a,b in PAIRS:
        for part in ("R1","R2"):
            mask=(panels.den.dt.year<=2018)==(part=="R1")
            cell=dict(a=a,b=b,part=part)
            for k,side in zip((a,b),"ab"):
                x=panels.loc[mask & (panels.path==k)]
                for field in ("X","K","net"):
                    cell[field+"_"+side]=fsum(x[field])*100/17
            for field in ("X","K","net"):
                change=cell[field+"_a"]-cell[field+"_b"]
                cell["delta_"+field]=change
                if (a,b) in PAIRS and field!="net":
                    key=f"S6-04:{a}~{b}:{part}:{field}"
                    row=family["rows"][key]
                    require(abs(row["pp"]-change)<=2.e-10,"contrast")
                    cell["pass_"+field]=row["money"]
                    for group in ("B7","B4"):
                        grid=family["grids"][group]["rows"][key]
                        for test in ("n","nmax"):
                            cell[field+"_"+group+"_"+test]=grid[test]
            totals.append(cell)
            ledger={}
            for k in (a,b):
                for r in ranks.loc[ranks.path==k].itertuples():
                    if r.part==part:
                        ledger.setdefault((r.ticker,r.vhod),{})[k]=(r.value,r.removed)
                    elif part=="R2" and r.part=="R1" and r.mark:
                        ledger.setdefault((r.ticker,r.vhod),{})[k]=(r.carry,False)
            by={}
            for (ticker,at),pair in ledger.items():
                x,drop=pair.get(a,(0.,False))
                y,out=pair.get(b,(0.,False))
                if at.year<2019 and part=="R2":
                    label="carry"
                elif len(pair)==2:
                    same=ends[a,ticker,at]==ends[b,ticker,at]
                    if same:
                        require(abs(x-y)<=2.e-12,"same completed flow")
                    label=("common" if same else "sale")+("_rank" if drop!=out else "")
                else:
                    label="only_a" if a in pair else "only_b"
                by.setdefault(label,[]).append((x-y,x*(not drop)-y*(not out)))
            split=[]
            for label in ("only_a","only_b","common_rank","common","sale","sale_rank","carry"):
                v=by.get(label,[])
                split.append(dict(a=a,b=b,part=part,group=label,n=len(v),
                             net=fsum(x for x,y in v)*100/17,K=fsum(y for x,y in v)*100/17))
            require(abs(fsum(v["K"] for v in split)-cell["delta_K"])<=2.e-10 and
                    abs(fsum(v["net"] for v in split)-cell["delta_net"])<=2.e-10,"K decomposition")
            details.extend(split)
    return dict(pairs=pd.DataFrame(totals),composition=pd.DataFrame(details))


def summarize(root,files,primary):
    scores=parse_entry(read(root,files,"selected/result.json"))
    family=parse_entry(read(root,files,"review/family.json"))
    review={name:table(root,files,"review/"+name+".parquet") for name in ("panels","ranks","support","effects")}
    rows=[]
    for p in ("CTRL",*PATHS):
        for v,obj in scores["S6-04:"+p].items():
            rows.append(dict(p=p,view=v,**{k:obj[k] for k in METRICS.split()},**obj["years"]))
    rights=table(root,files,"review/rights.parquet")
    prefix=table(root,files,location(files,"Q","prefix"))
    summary=dict(**describe(rights,prefix,primary,review,family),scores=pd.DataFrame(rows),support=review["support"],**subgroups(primary,{}),
                 **decompose(review["panels"],review["ranks"],family,primary["F"]),
                 **calendar(primary["F"]),causes=exchanges(primary["F"],primary["T"]))
    for k in ("S","V","C","P"):
        summary[k]=primary[k]
    require(len(summary["P"])==4617 and len(summary["composition"])==350,"coverage")
    return summary


def demo(label,primary):
    require(label in WAVES,"generated")
    root=TEMP/("S604_"+label)
    raw=checked_bytes(root/"wave.jsonl")
    require(sha(raw)==WAVES[label],"fixture origin")
    logs=list(map(parse_entry,raw.splitlines()))
    files,=[e["inventory"] for e in logs if e["event"]=="PUBLISHED" and e["role"]=="author"]
    summary=summarize(root/"author",select(files),primary)
    require(len(summary)==29 and sum(len(v.to_csv(index=False).encode())+4096 for v in summary.values())
            +262144<24*1024**2,"synthetic report budget")
    return {k:dict(rows=len(v),sha=sha(v.to_csv(index=False).encode())) for k,v in summary.items()}


def report():
    pin=sha(checked_bytes(PLAN))
    pair=checked_bytes(HERE/"pair01.jsonl")
    begin,end=list(map(parse_entry,pair.splitlines()))
    require(begin["event"]=="START" and begin["plan"]==pin and end["event"]=="PASS" and
            begin["receipts"]=={r:list(results(r,pin)) for r in ROLES},"unmatched inputs")
    public=begin["receipts"]["author"][1]
    plan=parse_entry(checked_bytes(PLAN))
    require(room(TEMP)>2*GIB+24*1024**2 and plan["receipts"]==receipt(),"space or lineage")
    FOLDER.mkdir()
    directory_sync(TEMP)
    with (HERE/"summary01.jsonl").open("xb") as f:
        emit=journal(f)
        now=time.monotonic()
        emit("START",plan=pin,pair=sha(pair),calls=0,limit=24*1024**2)
        try:
            directory_sync(HERE)
            main={k:table(TEMP/OUTPUT["author"],public,k+".parquet") for k in KEYS}
            items=summarize(TEMP/"S604_author_01/author",plan["files"]["author"],main)
            sizes=262144
            files={}
            for key,frame in items.items():
                data=frame.to_csv(index=False).encode()
                sizes+=len(data)+4096
                require(sizes<24*1024**2 and room(TEMP)>2*GIB+len(data),"size")
                files[key]=dict(rows=len(frame),sha=write(FOLDER/(key+".csv"),data))
            emit("SUCCESS",files=files,calls=0,seconds=time.monotonic()-now)
        except BaseException as e:
            emit("ERROR",reason=str(e),calls=0)
            raise


if __name__=="__main__":
    report()
