"""Audit only the three pinned artificial pairs, independently of trade scoring."""
from pathlib import Path
import math
import io
import sys
import json
import numpy as np
import pandas as pd

from wave_s603 import pins,sha,read,require,ROLES,TEMP,checked_bytes,packed
from store_s603 import IDS

HERE = Path(__file__).resolve().parent
WAVES = {
  "cash_02": "817f12bd5cf3da859bf52d22d9aa8676d747bd03cc5b470b491ffc43362426c3",
  "oracle_02": "353f1d63ea354cc159542ac2504a8f828cb69ee7be27af62fb8d238c7731729a",
  "matrix_02": "51942000fdd80ae71a4516e5f2496cc91bddfc571ba3cf04a28b48e65a1f2705"
}


def source(case):
    root = TEMP/("S603_"+case)
    body = read(root/"wave.jsonl",WAVES[case])
    rows = [json.loads(x) for x in body.splitlines()]
    require(rows[0]==dict(event="START",history=0,kind=case.split("_")[0],code=pins()),"start")
    require([r["event"] for r in rows]==["START"]+(["CALL"]*12+["PUBLISHED"])*2+["PASS"],"sequence")
    for role in ROLES:
        calls = [r for r in rows if r.get("role")==role]
        data = calls[-1]
        directory = root/role
        actual = {str(f.relative_to(directory)):sha(checked_bytes(f)) for f in directory.rglob("*") if f.is_file()}
        require(len(actual)==data["entries"]==305 and actual==data["inventory"],"inventory")
        csv = checked_bytes(directory/"attempts.csv").splitlines(True)
        require(len(csv)==13,"attempt csv")
        for i,k in enumerate(IDS):
            c = calls[i]
            require(c["registry"]==sha(b"".join(csv[:i+2])) and c["start"]["name"]==k and
                    c["start"]["attempt_id"].encode() in csv[i+1],"attempt order")
    return root,rows[-1]["result"]


def money(pos):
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
                closed.append((ticker,timestamps[entry],result))
                entry = None
    return closed


def ranking(folder):
    def get(name):
        return pd.read_parquet(io.BytesIO(checked_bytes(folder/(name+".parquet"))))
    positions = get("positions")
    closed = money(positions)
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


def test_pairs():
    for case in WAVES:
        folder,info = source(case)
        h = []
        for role in ROLES:
            data = {}
            for k in IDS[1:]:
                path, = (folder/role/"selected").glob("id_"+k.encode().hex()+"_*/primary")
                data[k] = ranking(path)
                require(len(data[k])==info["trades"][k.split(":")[-1]],"reported count")
            h.append(sha(packed(data)))
        require(h[0]==h[1],"role fingerprints before ranking")
        print(case,sum(info["trades"].values()),h[0])


if __name__=="__main__":
    test_pairs()
