"""Accounting ratios from signed reviews. No reweighting, price or entry simulation."""
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
import csv
import io
import sys
from cross_rounds import HERE, SIX, make_rows, get, require


def summary(episode,expected):
    p=SIX.parent/"S5"/("report"+episode)/"PATH.md"
    body=p.read_bytes()
    require(sha256(body).hexdigest()==expected,"published path")
    return [[x.strip() for x in s.strip("|").split("|")] for s in body.decode().splitlines()
            if s.startswith("| ") and s.split("|")[1].strip() in ("A","B","C")]


def entries():
    a=summary("02","0ad60a117944d407bbda2fc2027b4fb4c589e3d572f63e73b31e571651fa5cc3")
    b=summary("03","c72205400d6cd90bc5acba3ef1c479428d2ff5dbfe2ce93f94c38a8cf1d55a25")
    old={x[0]:int(x[1].replace(" ","")) for x in a if len(x)==11 and x[-1]=="0000"}
    new={x[0]:int(x[4].replace(" ","")) for x in b[:3]}
    require(old==dict(A=4186,B=788,C=1454) and new==dict(A=1694,B=194,C=219),"entry counts")
    return {"S502":old,"S503":new}


def create():
    records=[]
    def add(episode,name,n,size,gross,expense,net):
        mult=D(17*100)/(size*n)
        require(abs(net+expense-gross)<D("1e-10"),"identity")
        require(D(5)<=expense*mult<=D(10)+D("2e-12"),"commission")
        records.append(dict(episode=episode,name=name,n=n,gross_bps=gross*mult,fee_bps=expense*mult,
                            net_bps=net*mult))
    buys=entries()
    for r in make_rows():
        if r["episode"] not in buys:
            continue
        episode,k=r["episode"],r["center"]
        add(episode,k,buys[episode][k],D(2000)/2001,r["evening_gross"],-r["evening_saved"],r["evening_net"])
    for r in get("study03/three.csv"):
        k=r["name"]
        if k in ("REF","03-EARLY","03-A","03-UPPER","03-B","03-BASE","03-C"):
            add("S603",k.removeprefix("03-"),int(r["buys"]),D(1),D(r["gross"]),D(r["fee"]),D(r["net"]))
    require(len(records)==13,"rows")
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return s.getvalue().encode()


if __name__=="__main__":
    result=HERE/"unit.csv"
    raw=create()
    if sys.argv[1:]==["create"]:
        with result.open("xb") as f:
            require(f.write(raw)==len(raw),"short write")
    else:
        require(sys.argv[1:]==["verify"],"option")
    require(result.read_bytes()==raw,"report drift")
    print("PASS",sha256(raw).hexdigest())
