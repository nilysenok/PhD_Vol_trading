from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
from gates_s606 import mandatory
from screen_s606 import family,collect,earnings,YEARS,NAMES
from events_s606 import STEP,SYMBOLS,BRANCHES,START,WEEKDAYS
from fixture_s606 import DAY,MON,DATES,ZONE,pattern,bar
from coverage_s606 import masks,occupancy,MAIN,MATCHES,ADDED,support
from balance_s606 import accumulated
from matched_s606 import summary,match
from test_signals_s606 import solve,ROLES


def test_family():
    dates=pd.to_datetime([str(y)+"-01-05" for y in YEARS])
    index=pd.MultiIndex.from_product([dates,SYMBOLS],names=["den","ticker"])
    panel={p:index.to_frame(index=False).assign(X=0.,K=0.,net=0.) for p in NAMES}
    for path in ["A","B","C","E_A","E_B","E_C"]:
        panel[path].loc[:,"X"]=.002
        panel[path].loc[:,"K"]=-.003
    a,b=[family(panel,role,20978) for role in ROLES]
    assert a==b
    assert len(a["rows"])==124 and len(mandatory())==290
    for blocks,den in [("B7",128),("B4",16)]:
        g=a["grids"][blocks]
        assert len(g["winners"])==den
        for key,r in g["rows"].items():
            floor=(8 if ":R1:" in key else 16) if den==128 else 4
            assert r["n"]==(floor if key.endswith("X") else den)
            assert floor<=r["nmax"]<=den and r["current"]==den and r["holm"]==den
    assert sum(len(v[axis]["drop"]) for v in a["rows"].values() for axis in ("Y","P"))==2976
    assert sum(len(row["U"]) for grid in a["grids"].values() for row in grid["rows"].values())==17856


@pytest.mark.parametrize("role",ROLES)
@pytest.mark.parametrize("n,p",[(20,5),(19,5),(20,4),(30,17)])
def test_minimum(n,p,role):
    x=[(SYMBOLS[j%p],DAY+pd.Timedelta(days=j),1,k,2.-k,2.-k,Fraction(2-k),())
       for j in range(n) for k in (0,1)]
    a=summary(x,role)
    assert a["sign"]==1 and a["stable"] and a["weight"]==n
    assert a["left"]["enough"]==(n>=20 and p>=5)
    b=summary(x[::2],role)
    assert b["weight"]==0 and b["stable"] is None and b["sign"] is None
    assert all(v is None for v in b["original"].values())


def test_weight_changes_sign():
    def row(q,side,result):
        return ("AFLT",DAY,q,side,float(result),float(result),Fraction(result),())
    rows=[row(1,0,10)]*10+[row(1,1,1)]+[row(2,0,-12),row(2,1,0)]
    a,b=[summary(rows,role,True) for role in ROLES]
    assert a==b and a["sign"]==-1
    assert a["boundary_left"]["all"]["mean"]>a["boundary_right"]["all"]["mean"]
    values=[1.,2.**-54,-1.]
    for role in ROLES:
        fresh,q=accumulated(values,role)
        assert fresh==0 and q>0
        z=summary([("SBER",DAY,1,0,0.,0.,q,()),("SBER",DAY,1,1,0.,0.,Fraction(),())],role)
        assert not z["stable"] and z["sign"]==0 and z["exact"]["sign"]==1


def test_occupancy():
    f=pd.DataFrame({"ticker":["AFLT"]*4,"den":pd.bdate_range(DAY,periods=4)})
    trades=pd.DataFrame([("AFLT",DAY+70*STEP,MON+70*STEP),("AFLT",MON+pd.Timedelta(days=1)+70*STEP,pd.NaT)],
                        columns=["ticker","vhod","vyhod"])
    p=f.assign(net=[0.,.1,.2,0.],X=[-.01,.09,.19,0.])
    for role in ROLES:
        free,clean=occupancy(trades,f,role)
        assert list(free)==[True,False,True,False] and not any(clean)
        t=collect(trades,p,role)
        assert t.day.all() and not t.prompt.any()


def test_constructed_groups():
    tests=[solve(pattern(i)) for i in range(1,18)]
    entries=[]
    charges=[]
    controls={b for a,b in MATCHES}
    for n,d in enumerate(DATES[1::2]):
        for i,ticker in enumerate(SYMBOLS):
            z=dict(tests[(n+i)%17],den=d,ticker=ticker)
            for p in NAMES:
                z["free_"+p]=True
                if p=="REF":
                    continue
                z[p]=z["fill_"+p]=z["clean_"+p]=z[p.removeprefix("E_")]
                if p in controls and z[p]:
                    charges.append((p,ticker,d+70*STEP,"R1" if d.year<2019 else "R2",.5,.5,"1/2"))
            entries.append(z)
    f=pd.DataFrame(entries)
    a,b=[support(f,role) for role in ROLES]
    assert a==b and len(a)==242 and all(r["status"]=="PASS" for r in a)
    q=pd.DataFrame(charges,columns="path ticker entry part original fresh exact".split())
    a,b=[match(f,q,role) for role in ROLES]
    assert a==b
    expected=[5,4,6,5,5,4]*2
    for k,data in a.items():
        n=expected[list(a).index(k)%12]
        for omit,rec in data.items():
            years=(4 if k.endswith(":R1") else 3)-int(omit.isdigit())
            count=17-int(omit in SYMBOLS)
            assert rec["weight"]==years*count*n and rec["stable"] and rec["sign"]==0
            assert rec["left"]["dates"]==rec["right"]["dates"]==17*years
            assert rec["left"]["papers"]==rec["right"]["papers"]==count
