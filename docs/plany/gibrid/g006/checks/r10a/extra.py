"""Audit auxiliary exports, independent of the primary implementation."""
from hashlib import sha256
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from math import log,fsum
from inputs import verified,PROJECT,HERE
from model import signal,features,BASE,pair,KEYS,path,BREAK
from audit import periods

def audit_aux(out,big):
    for line in pd.read_csv(out/"manifest.csv").itertuples():
        file=PROJECT/line.relative_path
        assert file.parent.resolve() in (out.resolve(),big.resolve())
        assert file.stat().st_size==line.bytes and sha256(file.read_bytes()).hexdigest()==line.sha256
    print("Manifest SHA PASS")
    def eq(own,original,keys):
        a,b=[df.set_index(keys).sort_index() for df in (own,original)]
        assert a.index.is_unique and b.index.is_unique
        pd.testing.assert_index_equal(a.index,b.index,exact=False)
        for k in a:
            try:pd.testing.assert_series_equal(a[k],b[k],check_dtype=False,check_exact=k not in ["e","late","other","total"],rtol=1e-13,atol=1e-18)
            except AssertionError:
                mismatch=~(a[k].eq(b[k])|(a[k].isna()&b[k].isna()))
                print(k,int(mismatch.sum()),a[k][mismatch].head(),b[k][mismatch].head())
                raise
        print("PASS",len(a),list(a.columns))
    data=verified()
    via=[]; dates=[]; first=[]; support=[]
    for end,group in data.items():
        branch=int(end[:4])
        for ticker,(rv,table) in group.items():
            raw={}
            for t,o,c in table[["timestamp","open","close"]].itertuples(index=False,name=None):
                m=t.hour*60+t.minute
                if t.second==0 and 600<=m<=1100 and not m%10:
                    raw.setdefault(t.normalize(),[]).append((m,o,c))
            grid={}
            for day in rv:
                obs=raw.get(day,[])
                z,why=signal(obs); precision=0 if z is None else 64
                late,other=(fsum(log(c/o)**2 for m,o,c in obs if (m>=1080)==q) for q in (True,False))
                total=late+other
                if ticker=="IRAO" and day==BREAK:z=None;why="unknown"
                item=dict(e=late/total if z is not None else None,M=int(z is None),Z=z or 0,reason=why,late=late,other=other,total=total,z_precision=precision,date=day,ticker=ticker,end=end)
                grid[day]=item
                dates.append(item)
            rows=features(ticker,list(rv),rv,raw)
            first.append(dict(end=end,ticker=ticker,**{e:next(r["t"] for r in rows if r[e+"_back"]==0) for e in BASE}))
            for h in (1,5,22):
                pairs=list(pair(rows,rv,h))
                for r in pairs:
                    d=grid.get(r["d"],{})
                    via.append(dict(r,h=h,end=end,e=d.get("e"),z_precision=d.get("z_precision",0),
                              label_status="beyond_prefix" if r["tp"] is None else "positive" if r["Y"] else "zero"))
                for label,start,stop in periods(branch):
                    cells={key:[] for key in KEYS}
                    for r in pairs:
                        if r["tp"] is not None and r["tp"]<start:
                            for key in path(r):cells[key].append(r)
                    for key,v in cells.items():
                        good=[r for r in v if ticker!="IRAO" or r["tp"]!=BREAK]
                        support.append(dict(branch=branch,block=label,h=h,ticker=ticker,cell=str(key),n_dates=len(good),
                          active=len(good)>=22,n_zero=sum(r["Y"]==0 for r in good),n_break=len(v)-len(good),
                          first_target=good[0]["tp"] if good else None,last_target=good[-1]["tp"] if good else None))
    eq(pd.DataFrame(first),pd.read_csv(out/"first_available.csv",parse_dates=list(BASE)),["end","ticker"])
    measured=pd.read_parquet(big/"measured.parquet")
    assert measured.z_margin80.fillna("").eq("").all()
    eq(pd.DataFrame(dates),measured,["end","ticker","date"])
    history=pd.DataFrame(via)
    eq(history,pd.read_parquet(big/"history.parquet"),["end","ticker","h","t"])
    eq(pd.DataFrame(support),pd.read_csv(out/"support.csv",parse_dates=["first_target","last_target"]),["branch","block","h","ticker","cell"])
    f=pd.read_parquet(big/"forecast.parquet")
    f["end"]=f.branch.astype(str)+"-12-31"
    chk=f.merge(history[["end","ticker","h","t","e","z_precision","label_status"]],on=["end","ticker","h","t"],validate="many_to_one",suffixes=("","_ref"))
    assert len(chk)==len(f) and np.allclose(chk.e,chk.e_ref,rtol=1e-13,atol=1e-18,equal_nan=True)
    assert chk.z_precision.eq(chk.z_precision_ref).all()
    chk.loc[chk.tp.isna()&chk.label_status_ref.eq("positive"),"label_status_ref"]="outside_block"
    assert chk.label_status.eq(chk.label_status_ref).all()
    print("forecast auxiliary PASS")
    decision=pd.read_csv(HERE/"decision.csv").groupby(["h","hyp"]).accept.all().reset_index()
    eq(decision,pd.read_csv(out/"hypothesis.csv"),["h","hyp"])
    ledger=pd.read_csv(out/"R10A_EARLY_LEDGER.csv",keep_default_na=False,float_precision="round_trip")
    roster=pd.read_csv(out/"ROSTER.csv",keep_default_na=False)
    eq(roster,ledger,["branch","block","h","kind","rule","ticker","month"])
    assert ledger.full_openings.sum()==ledger.test2019_openings.sum()==0
    for r in ledger.itertuples():
        if r.kind!="loss":
            assert sorted(json.loads(r.source_loss_keys))==sorted(f"{r.branch}/{r.block}/{r.h}/{rule}" for rule in r.rule.split("-"))
    print("PASS loss keys")
if __name__=="__main__": audit_aux(*map(Path,sys.argv[1:]))
