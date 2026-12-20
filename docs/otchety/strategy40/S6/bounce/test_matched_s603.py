"""Prespecified near-zero and support examples, independent of the book builders."""
import math
from random import Random
import pandas as pd
import pytest
from matched_s603 import author,independent,match,SYMBOLS

D=pd.Timestamp("2016-01-05")


def verify(rows):
    a=author(rows)
    b=independent(rows)
    assert a==b
    other=list(rows)
    Random(603).shuffle(other)
    assert author(other)==independent(other)==a
    return a


def test_composition():
    rows=[]
    for name in SYMBOLS[:5]:
        for q,side,n,value in [(0,0,9,-9),(0,1,1,-10),(1,0,1,2),(1,1,9,1)]:
            for i in range(n):
                rows.append((name,D+pd.Timedelta(days=len(rows)),q,side,value/10000,0))
    raw=sum((1-2*x[3])*x[4] for x in rows)*10000/50
    assert raw==pytest.approx(-7.8)
    a=verify(rows)
    assert a["D"]==pytest.approx(1) and a["sign"]==1 and a["weight"]==a["cells"]==10
    assert a["left"]["enough"] and a["right"]["enough"]
    b=verify(rows[:9]+rows[10:])
    assert (b["left"]["dates"],b["right"]["dates"])==(41,49)
    c=verify(rows[20:])
    assert not c["left"]["enough"] and c["D"]==pytest.approx(1)


@pytest.mark.parametrize("value,sign",[(1.,0),(math.nextafter(1.,2.),1),(math.nextafter(1.,0.),-1)])
def test_close_to_zero(value,sign):
    rows=[("AFLT",D+pd.Timedelta(days=i),0,i//3,x,0)
          for i,x in enumerate((2.**40,value,-2.**40,1.,1.,-1.))]
    r=verify(rows)
    assert r["sign"]==sign and r["D"]==float((value-1.)*10000/3)


@pytest.mark.parametrize("n,k",[(19,5),(20,5),(20,4)])
def test_overlap(n,k):
    rows=[(name,day,q,side,.001,0) for name in SYMBOLS[:k] for q,side in [(0,0),(1,1)]
          for day in pd.bdate_range(D,periods=n)]
    r=verify(rows)
    assert r["D"] is None and r["sign"] is None and r["weight"]==0 and not r["left"]["enough"]
    assert r["all_left"]["dates"]==n and r["left"]["papers"]==0
    z=verify([(p,d,1,s,v,t) for p,d,q,s,v,t in rows])
    assert z["D"]==0 and z["sign"]==0
    assert z["right"]["enough"]==(n>=20 and k>=5)


def test_select_before_blocking():
    items=[]
    ranks=[]
    for i in range(6):
        name=SYMBOLS[0]
        day=D+pd.Timedelta(days=i)
        yes=i%2==0
        items.append(dict(ticker=name,den=day,quarter=2,j=0 if yes else 2,F=100.,O0=99. if yes else 100.,
                          A=yes,B=True,C=yes,EQ=(not yes) if i<4 else yes,q_side=0 if yes else 1,
                          z_side=-1 if yes else 0,fill_BASE=True,fill_UPPER=True,fill_EARLY=yes,
                          fill_C=False,fill_EQ=False))
        for p in (["BASE","UPPER","EARLY"] if yes else ["BASE","UPPER"]):
            for part in ("R","R1"):
                ranks.append(dict(ticker=name,vhod=day+pd.Timedelta(minutes=1100),part=part,path=p,
                                  value=1. if part=="R" else .01*int(yes),carry=.99,removed=True))
    a,b=(match(pd.DataFrame(items),pd.DataFrame(ranks),role) for role in ("author","independent"))
    assert a==b and sum(map(len,a.values()))==129
    c=a["C_R1"]["all"]
    assert c["left"]["buys"]==c["right"]["buys"]==2
    assert c["left"]["below"]==c["right"]["above"]==2
    assert a["C_R1"]["2016"]["D"] is None and c["D"]==100.
    assert a["A_R1"]["all"]["D"] is None and a["B_R2"]["all"]["D"] is None
