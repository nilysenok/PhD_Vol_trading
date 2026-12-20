"""Saved projections only. Eighteen role-specific books, one continuous financial calendar."""
from pathlib import Path
import sys
import gc
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SIX=HERE.parent
sys.path[:0]=[str(SIX/"conflict"),str(SIX/"market"),str(SIX/"preflight"),str(SIX)]
from saved import read,table,compare,KRUGI,TEMP,ROLES,require,sha,checked_bytes,parse_entry
from cashflow import first,second
from revision_market_check02 import publishable
from revision_counter_check import publication
from overlap_s605 import KEYS,attach
from flows_s605 import flow
from source_s605 import NAMES as PATHS
from pair_audit_s605 import WAVES
from parts01 import reconcile
from balance_s605 import campaigns,combine
from check_matched_s605 import reconstruct
from trace_s605 import verify as trace_check
from screen_s605 import support,matched_support
from gates_s605 import decide

BOOK="positions dni source_calendar rate ledger trades best5_selected decisions orders events".split()
EXTRA="review/family.json review/holds.parquet review/panels.parquet review/rights.parquet review/ranks.parquet review/support.parquet selected/result.json".split()


def location(files,p,key):
    start="selected/id_"+("S6-05:"+p).encode().hex()+"_"
    tail="/primary/"+key+".parquet"
    tab,=[f for f in files if f.startswith(start) and f.endswith(tail)]
    return tab


def select(files):
    keep={location(files,p,k) for k in BOOK for p in PATHS}|set(EXTRA)
    keep.add(location(files,"ALL","prefix"))
    require(len(keep)==188,"inventory")
    return {f:files[f] for f in sorted(keep)}


def measure(role,root,files,emit):
    require(role in ROLES,"role")
    rights=table(root,files,"review/rights.parquet")
    reported=table(root,files,"review/panels.parquet")
    checks=table(root,files,"review/ranks.parquet")
    holds=table(root,files,"review/holds.parquet")
    abc=parse_entry(read(root,files,"review/family.json"))
    scores=parse_entry(read(root,files,"selected/result.json"))
    inventory=table(root,files,"review/support.parquet")
    counts=pd.DataFrame(support(rights,role)+list(matched_support(abc["match"])))
    pd.testing.assert_frame_equal(inventory,counts,check_exact=True)
    views={p.split(":")[-1]:{k:dict(metrics=w) for k,w in v.items()} for p,v in scores.items()}
    require(decide(views,counts,abc["rows"],role,abc["match"],abc["absolute"])==abc["decision"],"gates")
    batches=[]
    frames={}
    bound=None
    streams=[]
    for i,p in enumerate(PATHS):
        emit("BEGIN",name=p)
        source={k:table(root,files,location(files,p,k)) for k in BOOK}
        market=source["positions"].drop(columns=["position"])
        statement=tuple(sha(v.to_parquet(index=False)) for v in (market,source["source_calendar"],source["rate"]))
        if bound is None:
            bound=statement
        require(bound==statement,"price, date or rate discrepancy")
        del market
        if p=="ALL":
            trace_check(rights,table(root,files,location(files,"ALL","prefix")),source["positions"],role)
        events=flow(p,source,rights)
        streams.append(events.assign(path=p))
        record=(first if role=="author" else second)(i,source,events)
        for k,f in record.items():
            frames.setdefault(k,[]).append(f)
        panel,rank=reconcile(source,role)
        for t,full in ((panel,reported),(rank,checks)):
            sub=full.loc[full.path==p,list(t)].reset_index(drop=True)
            pd.testing.assert_frame_equal(t.reset_index(drop=True),sub,check_dtype=False,check_exact=True)
        batches.append(campaigns(p,source,rank,role,holds))
        del source
        gc.collect()
        emit("DONE",name=p)
    data={}
    for k,blocks in frames.items():
        nonempty=[x for x in blocks if len(x)] or blocks[:1]
        require(all(list(t)==list(nonempty[0]) for t in nonempty),"schema "+k)
        data[k]=pd.DataFrame({col:np.concatenate([t[col].to_numpy(dtype=object) for t in nonempty])
                              for col in nonempty[0]})
    for k in ("D","J","R","H","T"):
        data[k]=publishable(k,data[k])
    for k in ("U","S","C"):
        data[k]=publication(k,data[k])
    marks={(r.path,r.ticker,r.entry):r.stop for r in holds.itertuples() if r.marked}
    require(len(marks)==int(data["T"].exit.isna().sum()),"censor count")
    attach(role,data,marks)
    require(set(data)==set(KEYS),"output schema")
    d=reported.rename(columns={"ticker":"t","X":"xs","eksp":"exp"})
    d["d"]=d.den.dt.strftime("%Y-%m-%d")
    d["i"]=d.path.map({p:i for i,p in enumerate(PATHS)})
    comp=data["D"].merge(d,on=["i","t","d"],validate="one_to_one")
    require(len(comp)==len(d)==len(data["D"]),"calendar size")
    for field in ("net","exp","xs"):
        require((abs(comp[field+"_x"]-comp[field+"_y"])<=2.e-12).all(),"daily "+field)
    for k,v in data.items():
        fields=KEYS[k].split()
        require(not v.duplicated(fields).any() and not v[fields].isna().any().any(),"duplicate key")
        if k=="L":
            for col in ("i","j","overlap"):
                v[col]=v[col].astype("int64")
        data[k]=v.sort_values(fields).reset_index(drop=True)
    # All streams share the ordered calendar. Build columns with an explicit dtype
    # to retain an all-null numeric field even when one path has no purchases.
    data["F"]=pd.DataFrame({key:pd.Series(np.concatenate([t[key].to_numpy() for t in streams]),
                                         dtype=streams[0][key].dtype) for key in streams[0]})
    data["G"]=combine(batches)
    data["W"]=reconstruct(role,data["G"],rights,abc)
    return data


def match(a,b):
    report=compare({k:a[k] for k in KEYS},{k:b[k] for k in KEYS})
    for key in ("F","G","W"):
        pd.testing.assert_frame_equal(a[key],b[key],check_exact=True)
        report[key]=dict(rows=len(a[key]),max_abs=0.)
    return report


def artificial(scenario,emit):
    require(scenario in WAVES,"generated only")
    folder=TEMP/("S605_"+scenario)
    raw=checked_bytes(folder/"wave.jsonl")
    require(sha(raw)==WAVES[scenario],"fixture")
    log=list(map(parse_entry,raw.splitlines()))
    require(log[-1]["event"]=="PASS","fixture seal")
    for role in ROLES:
        files,=[e["inventory"] for e in log if e["event"]=="PUBLISHED" and e["role"]==role]
        subset=select(files)
        emit("ROLE",role=role,decision="SYNTHETIC",scope=scenario,signatures=len(subset),keys=sha(str(sorted(subset.items())).encode()),calls=0)
        yield role,measure(role,folder/role,subset,emit)
