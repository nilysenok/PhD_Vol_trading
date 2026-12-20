"""Audit only the three pinned artificial pairs, independently of trade scoring."""
from pathlib import Path
import math
import io
import sys
import json
import numpy as np
import pandas as pd

from wave_s605 import pins,sha,read,require,ROLES,TEMP,checked_bytes,packed
from store_s605 import IDS

HERE = Path(__file__).resolve().parent
WAVES = {
  "cash_01":"519dc65dcb59224ff388dba68aca42c7897d99f0c46793c4f4a17fe3ce8df77f",
  "oracle_01":"9ce1b01b52849c13c593a043ac6b94a045a9354687f0eb36e72d799a4d51673c",
  "matrix_01":"a51c8b733ed47f08e7f078096f67d55bca621d57a41b5280da1d6de0904007f4",
}


def source(case):
    root = TEMP/("S605_"+case)
    body = read(root/"wave.jsonl",WAVES[case])
    rows = [json.loads(x) for x in body.splitlines()]
    require(rows[0]==dict(event="START",history=0,kind=case.split("_")[0],code=pins()),"start")
    require([r["event"] for r in rows]==["START"]+(["CALL"]*19+["PUBLISHED"])*2+["PASS"],"sequence")
    require(len({x["start"]["attempt_id"] for x in rows if x["event"]=="CALL"})==38,"attempt IDs")
    for role in ROLES:
        calls = [r for r in rows if r.get("role")==role]
        data = calls[-1]
        require(data["charged"]<=256*1024**2,"budget")
        directory = root/role
        actual = {str(f.relative_to(directory)):sha(checked_bytes(f)) for f in directory.rglob("*") if f.is_file()}
        require(len(actual)==data["entries"]==446 and actual==data["inventory"],"inventory")
        csv = checked_bytes(directory/"attempts.csv").splitlines(True)
        require(len(csv)==20,"attempt csv")
        for i,k in enumerate(IDS):
            c = calls[i]
            require(c["registry"]==sha(b"".join(csv[:i+2])) and c["start"]["name"]==k and
                    c["start"]["attempt_id"].encode() in csv[i+1],"attempt order")
    return root,rows[-1]["result"]


def money(pos,seen):
    closed = []
    for ticker,frame in pos.groupby("ticker",sort=True):
        x = frame.position.to_numpy()
        o,c = frame.open.to_numpy(),frame.close.to_numpy()
        timestamps = pd.DatetimeIndex(frame.vremya)
        prior = np.r_[0.,x[:-1]]
        cash = prior*np.log(o/np.r_[o[0],c[:-1]])
        cash += prior*.87*frame["div"].to_numpy()
        cash += x*np.log(c/o)
        cash -= abs(x-prior)*.0005
        balance = before = 0.
        entry = None
        for j,z in enumerate(cash):
            if x[j]>prior[j]:
                entry,before = j,balance
            balance += float(z)
            if x[j]<prior[j] or (j+1==len(x) and x[j]):
                require(entry is not None,"missing entry")
                result = balance-before
                key=(ticker,timestamps[entry],timestamps[j])
                flow=sha(cash[entry:j+1].tobytes())
                fresh=math.fsum(cash[entry:j+1])
                seen.setdefault(key,[]).append((flow,fresh,result))
                closed.append((ticker,timestamps[entry],result))
                entry = None
    return closed


def ranking(folder,seen):
    def get(name):
        return pd.read_parquet(io.BytesIO(checked_bytes(folder/(name+".parquet"))))
    positions = get("positions")
    closed = money(positions,seen)
    actual = get("trades")
    ordered = get("best5_ranking")
    selected = get("best5_selected")
    count = min(len(closed),max(1,round(.05*len(closed))))
    require(len(closed)==len(actual)==len(ordered) and len(selected)==count,"trade count")
    ids = sorted(range(len(closed)),key=lambda i:(-closed[i][2],closed[i][1],closed[i][0]))
    require(ids==list(ordered.trade_id) and ids[:count]==list(selected.trade_id),"rank order")
    for i,rec in enumerate(actual.itertuples()):
        symbol,entry,result = closed[i]
        require((rec.ticker,rec.vhod,rec.trade_id)==(symbol,entry,i) and
                float.hex(result)==float(rec.rezultat).hex(),"cash before ranking")
    require(list(ordered.removed)==[i<count for i in range(len(closed))],"removed keys")
    return [(t,d.isoformat(),float(v).hex()) for t,d,v in closed]


def corroborate(directory):
    from fractions import Fraction as Q
    from collections import defaultdict
    root=directory/"review"
    rights=pd.read_parquet(io.BytesIO(checked_bytes(root/"rights.parquet")))
    ranks=pd.read_parquet(io.BytesIO(checked_bytes(root/"ranks.parquet")))
    family=json.loads(checked_bytes(root/"family.json"))
    signs,omitted,absent=0,0,0
    values=defaultdict(list)
    by_day={(r.ticker,r.den):r for r in rights.itertuples()}
    for r in ranks.itertuples():
        if r.part!="R":
            values[r.path,r.part].append((by_day[r.ticker,r.vhod.normalize()],Q(float(r.value))))
    for key,tests in family["match"].items():
        center,control,part=key.split("_")
        for skip,item in tests.items():
            cells=defaultdict(lambda:[[],[]])
            for r,net in values[control,part]:
                if skip in (r.ticker,str(r.den.year)):
                    continue
                require(getattr(r,"fill_"+control),"D purchase")
                distance=Q(getattr(r,"h_"+center[0]))
                require(distance>0,"h")
                side=0 if getattr(r,center) else 1
                cells[r.ticker,1+int(distance>Q(1,2))][side].append((r.den,net))
            mass=0
            pieces=[]
            inventories=[]
            coverage=[set(),set()]
            for (name,q),(yes,no) in sorted(cells.items()):
                n,m=len(yes),len(no)
                if n*m==0:
                    continue
                w=min(n,m)
                pieces.append((sum(x[1] for x in yes)*m-sum(y[1] for y in no)*n)*w/(m*n))
                inventories.append([name,q,n,m,w])
                for i,group in enumerate([yes,no]):
                    coverage[i].update((name,d) for d,z in group)
                mass+=w
            require(item["inventory"]==inventories and item["weight"]==mass,"cells")
            for pairs,side in zip(coverage,["left","right"]):
                n=len(pairs)
                dates=len({d for _,d in pairs})
                papers=len({s for s,_ in pairs})
                require(item[side]==dict(buys=n,papers=papers,dates=dates,enough=dates>=20 and papers>=5),"coverage")
            if mass:
                result=sum(pieces)*10000/mass
                require(item["D"]==float(result) and item["sign"]==int(result>0)-int(result<0),"D sign")
                signs+=1
            else:
                require(item["D"] is None and item["sign"] is None,"absent estimate")
                absent+=1
            omitted+=int(skip!="all")
    require(omitted==287 and signs+absent==301,"omissions")
    return signs,absent


def drift(seen,root,signs):
    spans=[]
    for group in seen.values():
        require(len({x[:2] for x in group})==1,"different cash flows for same interval")
        spans.append(max(x[2] for x in group)-min(x[2] for x in group))
    r=pd.read_parquet(io.BytesIO(checked_bytes(root/"ranks.parquet")))
    h=pd.read_parquet(io.BytesIO(checked_bytes(root/"holds.parquet")))
    if len(h):
        z=r[r.part=="R"].merge(h,left_on=["ticker","vhod","path"],
                               right_on=["ticker","entry","path"],validate="one_to_one")
        g=z.groupby(["ticker","vhod","stop"])
        changes=int(g.removed.nunique().gt(1).sum())
        require(len(g)==len(seen) and len(z)==len(h),"holding coverage")
    else:
        changes=0
    return (*signs,len(seen),sum(x>0 for x in spans),max(spans,default=0.),changes)


def test_pairs():
    unique=set()
    for case in WAVES:
        folder,info=source(case)
        h=[]
        for role in ROLES:
            data,seen={},{}
            for k in IDS[1:]:
                path,=(folder/role/"selected").glob("id_"+k.encode().hex()+"_*/primary")
                data[k]=ranking(path,seen)
                require(len(data[k])==info["trades"][k.split(":")[-1]],"reported count")
            signs=corroborate(folder/role)
            signs=drift(seen,folder/role/"review",signs)
            h.append((sha(packed(data)),signs))
        unique.update(x["start"]["attempt_id"] for x in map(json.loads,read(folder/"wave.jsonl").splitlines())
                      if x["event"]=="CALL")
        require(h[0]==h[1],"role fingerprints before ranking")
        print(case,sum(info["trades"].values()),h[0])
    require(len(unique)==38*len(WAVES),"repeated attempt")


if __name__=="__main__":
    test_pairs()
