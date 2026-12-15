"""Read only explicitly named early R10A output tables after independent run."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit import CACHE,KEYS
from inputs import HERE
from synthetic import guard
import sys

def compare(left,right,keys):
    print(left.name,right.name)
    def frame(path):
        x=pd.read_csv(path,float_precision="round_trip") if path.suffix==".csv" else pd.read_parquet(path)
        for k in ("t","d","tp","end"):
            if k in x:x[k]=pd.to_datetime(x[k])
        if "block" in x:x["block"]=x["block"].astype(str)
        for k in ("ticker","month"):
            if k in keys:x[k]=x[k].fillna("" if k=="ticker" else 0)
        if "month" in keys:
            x["month"]=x.month.map(lambda v:int(float(str(v).split("-")[-1])))
            x.loc[x.kind=="loss",["idx","changed"]]=x.loc[x.kind=="loss",["idx","changed"]].fillna(0)
        if path.name=="cells.parquet":
            assert (x.loc[x.cell=="()","queries"]>0).all()
            x[["queries","labeled"]]=x.groupby(["branch","block","h","ticker"])[["queries","labeled"]].transform("max")
        if "branch" in x:assert x.branch.isin([2016,2018]).all()
        assert not x.duplicated(keys).any()
        return x.set_index(keys).sort_index()
    mine=frame(left)
    theirs=frame(right)
    pd.testing.assert_index_equal(mine.index,theirs.index,exact=False)
    differences=[]
    tolerable={"m17","day","within","q5","q22","q63","s5","s22","s63"}
    for k in mine.columns:
        if k not in theirs.columns:
            differences.append(("absent",k))
            continue
        a,b=mine[k],theirs[k]
        both=a.isna()&b.isna()
        delta=~(a.eq(b)|both)
        if delta.any():
            if k in tolerable:
                mx=(a[delta]-b[delta]).abs().max()
                print(k,"roundoff",sum(delta),"max abs",mx)
                if np.allclose(a,b,rtol=1e-13,atol=1e-13,equal_nan=True) and ((np.sign(a)==np.sign(b))|both).all():
                    continue
            differences.append((k,sum(delta),a[delta].head(1).to_dict(),b[delta].head(1).to_dict()))
    if "full_openings" in theirs:
        assert theirs.full_openings.eq(0).all() and theirs.test2019_openings.eq(0).all()
    print(len(mine),"rows",len(mine.columns),"fields")
    if differences:print("FAIL",differences)
    return not differences

if __name__=="__main__":
    guard()
    assert len(sys.argv)==7
    pairs=[(CACHE/"forecast.parquet",KEYS+["ticker","t"]),(CACHE/"cells.parquet",KEYS+["ticker","cell"]),
           (HERE/"SHA.csv",["end","source","ticker"]),(HERE/"first.csv",["end","ticker"]),
           (HERE/"decision.csv",["branch","h","hyp"]),(HERE/"ledger.csv",KEYS+["kind","rule","ticker","month"])]
    assert all([compare(source,Path(target),keys) for (source,keys),target in zip(pairs,sys.argv[1:])])
    print("R10A MATCH")
