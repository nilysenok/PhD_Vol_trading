"""Saved projections only. Nineteen role-specific books, one continuous financial calendar."""
from pathlib import Path
import sys
import gc
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SIX=HERE.parent
sys.path[:0]=[str(SIX/"rotation"),str(SIX/"market"),str(SIX/"preflight"),str(SIX)]
from saved import read,table,compare,KRUGI,TEMP,ROLES,require,sha,checked_bytes,parse_entry
from cashflow import first,second
from revision_market_check02 import publishable
from revision_counter_check import publication
from overlap_s604 import KEYS,attach
from flows_s604 import flow
from source_s604 import NAMES as PATHS
from pair_audit_s604 import WAVES
from parts01 import reconcile

BOOK="positions dni source_calendar rate ledger trades best5_selected decisions orders events".split()
EXTRA="review/family.json review/effects.parquet review/panels.parquet review/rights.parquet review/ranks.parquet review/support.parquet selected/result.json".split()


def location(files,p,key):
    start="selected/id_"+("S6-04:"+p).encode().hex()+"_"
    tail="/primary/"+key+".parquet"
    tab,=[f for f in files if f.startswith(start) and f.endswith(tail)]
    return tab


def select(files):
    keep={location(files,p,k) for k in BOOK for p in PATHS}|set(EXTRA)
    keep.update(location(files,p,"campaigns") for p in PATHS[1:])
    keep.add(location(files,"Q","prefix"))
    require(len(keep)==216 and len(PATHS)==19,"inventory")
    return {f:files[f] for f in sorted(keep)}


def measure(role,root,files,emit):
    require(role in ROLES,"role")
    rights=table(root,files,"review/rights.parquet")
    reported=table(root,files,"review/panels.parquet")
    checks=table(root,files,"review/ranks.parquet")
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
        if p!="REF":
            source["campaigns"]=table(root,files,location(files,p,"campaigns"))
        events=flow(p,source,rights)
        streams.append(events.assign(path=p))
        record=(first if role=="author" else second)(i,source,events)
        totals={(r.t,pd.Timestamp(r.entry)):r.net for r in record["T"].itertuples()}
        for entry in events[events.entry.notna()].itertuples():
            net=totals.pop((entry.i,entry.entry))
            require(abs(net-entry.hold-entry.delay-entry.dividends+entry.commission)<=2e-12,"trade split")
        require(not totals,"missing split")
        for k,f in record.items():
            frames.setdefault(k,[]).append(f)
        panel,rank=reconcile(source,role)
        for t,full in ((panel,reported),(rank,checks)):
            sub=full.loc[full.path==p,list(t)].reset_index(drop=True)
            pd.testing.assert_frame_equal(t.reset_index(drop=True),sub,check_dtype=False,check_exact=True)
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
    attach(role,data)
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
    return data


def match(a,b):
    f,g=a["F"],b["F"]
    require(list(f)==list(g) and len(f)==len(g),"flow count")
    pd.testing.assert_frame_equal(f,g,check_exact=True)
    report=compare({k:a[k] for k in KEYS},{k:b[k] for k in KEYS})
    return dict(**report,F=dict(rows=len(f),max_abs=0.))


def artificial(scenario,emit):
    pins=WAVES
    require(scenario in pins,"generated only")
    folder=TEMP/("S604_"+scenario)
    raw=checked_bytes(folder/"wave.jsonl")
    require(sha(raw)==pins[scenario],"fixture")
    log=list(map(parse_entry,raw.splitlines()))
    result=[]
    for role in ROLES:
        files,=[e["inventory"] for e in log if e["event"]=="PUBLISHED" and e["role"]==role]
        subset=select(files)
        emit("ROLE",role=role,signatures=len(subset),keys=sha(str(sorted(subset.items())).encode()))
        result.append(measure(role,folder/role,subset,emit))
        emit("SEALED",role=role)
    return result
