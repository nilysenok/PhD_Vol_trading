"""Descriptive tables after role agreement. No policy selection or trade simulation."""
import time
from pathlib import Path
from math import fsum
import numpy as np
from publish_s607 import (HERE,ROLES,PLAN,KEYS,PATHS,TEMP,OUTPUT,write,journal,table,read,sha,
                        parse_entry,checked_bytes,require,directory_sync,receipt,results,room,GIB,pd)
from measure_s607 import select,location,WAVES
from period_s607 import subgroups
from coverage_s607 import PAIRS,EXTRA
from process_s607 import describe
from risk_s607 import shared,trims

FOLDER=TEMP/"S607_report_01"
METRICS="sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct mera without_best5 vhodov ekspoziciya_pct"


def decompose(panels,ranks,family):
    totals=[]
    details=[]
    for a,b in PAIRS+EXTRA:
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
                    key=f"S6-07:{a}~{b}:{part}:{field}"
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
            for (_,at),pair in ledger.items():
                x,drop=pair.get(a,(0.,False))
                y,out=pair.get(b,(0.,False))
                if at.year<2019 and part=="R2":
                    label="carry"
                elif len(pair)==2:
                    label="rank" if drop!=out else "common"
                    require(abs(x-y)<=2.e-12,"same entry changed")
                else:
                    label="only_a" if a in pair else "only_b"
                by.setdefault(label,[]).append((x-y,x*(not drop)-y*(not out)))
            split=[]
            for label in ("only_a","only_b","rank","common","carry"):
                v=by.get(label,[])
                split.append(dict(a=a,b=b,part=part,group=label,n=len(v),
                             net=fsum(x for x,y in v)*100/17,K=fsum(y for x,y in v)*100/17))
            require(abs(fsum(v["K"] for v in split)-cell["delta_K"])<=2.e-10 and
                    abs(fsum(v["net"] for v in split)-cell["delta_net"])<=2.e-10,"K decomposition")
            details.extend(split)
    return dict(pairs=pd.DataFrame(totals),composition=pd.DataFrame(details))


def calendar(f):
    d=f.copy()
    d["part"]=np.where(d.den.dt.year<2019,"R1","R2")
    d["late"]=d.entry.dt.hour.eq(18)&d.entry.dt.minute.gt(20)
    d["same_open"]=d.entry.eq(d.opening)
    d["changed"]=d.active_at_1750.ne(d.active_at_1820)
    d["zero_v"]=d.volume.eq(0.)&d.entry.notna()
    d["unclosed"]=d.entry.notna()&d.exit.isna()
    specs=["path session part state","path session part state reason own","path session part own"]
    ans={}
    for fields,name in zip(specs,("state","execution","time")):
        records=[]
        keys=fields.split()
        for key,x in d.groupby(keys,dropna=False):
            fills=x.loc[x.entry.notna()]
            records.append(dict(zip(keys,key),n=len(x),dates=x.den.nunique(),symbols=x.i.nunique(),
                          allowed=int(x.allowed.sum()),selected=int(x.selected.sum()),filled=len(fills),
                          fill_dates=fills.den.nunique(),fill_names=fills.i.nunique(),
                          wait_n=x.wait.count(),wait=fsum(x.wait.dropna()),paid_wait_n=fills.wait.count(),
                          paid_wait=fsum(fills.wait.dropna()),
                          gap=fsum(fills.gap),exit_gap=fsum(fills.exit_gap.dropna()),
                          **{k:int(x[k].sum()) for k in ("late","same_open","changed","zero_v","unclosed")}))
        ans[name]=pd.DataFrame(records)
    return ans


def summarize(root,files,primary,total):
    scores=parse_entry(read(root,files,"selected/result.json"))
    family=parse_entry(read(root,files,"review/family.json"))
    review={name:table(root,files,"review/"+name+".parquet") for name in ("panels","ranks","support","holds")}
    rows=[]
    for p in ("CTRL",*PATHS):
        for v,obj in scores["S6-07:"+p].items():
            rows.append(dict(p=p,view=v,**{k:obj[k] for k in METRICS.split()},**obj["years"]))
    rights=table(root,files,"review/rights.parquet")
    prefix=table(root,files,location(files,"Q","prefix"))
    summary=dict(**describe(rights,prefix,primary,review,family,total),scores=pd.DataFrame(rows),support=review["support"],**subgroups(primary,{}),
                 **decompose(review["panels"],review["ranks"],family),**calendar(primary["F"]))
    summary.update(shared(primary,summary["ranked"]))
    summary["trimmed"]=trims(review,table(root,files,location(files,"Q","rate")),summary["ranked"])
    for k in ("S","V","C","P","O"):
        summary[k]=primary[k]
    require(len(summary["P"])==8100 and len(summary["composition"])==410 and len(summary)==51,"coverage")
    require(len(summary["tests"])==202 and len(summary["masks"])==14400 and
            len(summary["sensitivity"])==1032 and len(summary["support"])==242,"inventory")
    return summary


def demo(label,primary):
    require(label in ("cash_01","oracle_01","matrix_01"),"generated")
    root=TEMP/("S607_"+label)
    raw=checked_bytes(root/"wave.jsonl")
    require(sha(raw)==WAVES[label],"fixture origin")
    logs=list(map(parse_entry,raw.splitlines()))
    files,=[e["inventory"] for e in logs if e["event"]=="PUBLISHED" and e["role"]=="author"]
    summary=summarize(root/"author",select(files),primary,None)
    require(len(summary)==51 and sum(len(v.to_csv(index=False).encode())+4096 for v in summary.values())
            +262144<24*1024**2,"synthetic report budget")
    return {k:dict(rows=len(v),bytes=len(v.to_csv(index=False).encode()),sha=sha(v.to_csv(index=False).encode())) for k,v in summary.items()}


def report():
    pin=sha(checked_bytes(PLAN))
    pair=checked_bytes(HERE/"pair01.jsonl")
    begin,end=list(map(parse_entry,pair.splitlines()))
    require(begin["event"]=="START" and begin["plan"]==pin and end["event"]=="PASS" and
            begin["receipts"]=={r:list(results(r,pin)) for r in ROLES},"unmatched inputs")
    public=begin["receipts"]["author"][1]
    plan=parse_entry(checked_bytes(PLAN))
    require(room(TEMP)>5*GIB+24*1024**2 and plan["receipts"]==receipt(),"space or lineage")
    FOLDER.mkdir()
    directory_sync(TEMP)
    with (HERE/"summary01.jsonl").open("xb") as f:
        emit=journal(f)
        now=time.monotonic()
        emit("START",plan=pin,pair=sha(pair),calls=0,limit=24*1024**2)
        try:
            directory_sync(HERE)
            main={k:table(TEMP/OUTPUT["author"],public,k+".parquet") for k in KEYS}
            from publish_s607 import PAIR
            record=list(map(parse_entry,checked_bytes(PAIR).splitlines()))
            total=record[0]["spec"]["before"]["N"]
            require(total==21134 and record[0]["spec"]["before"]==record[-3]["before"],"N")
            items=summarize(TEMP/"S607_author_01/author",plan["files"]["author"],main,total)
            sizes=262144
            files={}
            for key,frame in items.items():
                data=frame.to_csv(index=False).encode()
                sizes+=len(data)+4096
                require(sizes<24*1024**2 and room(TEMP)>5*GIB+len(data),"size")
                files[key]=dict(rows=len(frame),sha=write(FOLDER/(key+".csv"),data))
            emit("SUCCESS",files=files,calls=0,seconds=time.monotonic()-now)
        except BaseException as e:
            emit("ERROR",reason=str(e),calls=0)
            raise


if __name__=="__main__":
    report()
