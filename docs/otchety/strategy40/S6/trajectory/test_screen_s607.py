from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
from gates_s607 import mandatory
from screen_s607 import family,collect,earnings,YEARS,NAMES
from events_s607 import STEP,SYMBOLS,BRANCHES,START,WEEKDAYS
from fixture_s607 import DAY,MON,DATES,pattern,bar
from coverage_s607 import masks,occupancy,MAIN,MATCHES,ADDED,support
from balance_s607 import accumulated
from matched_s607 import summary,match
from test_signals_s607 import solve,ROLES


def test_family():
    dates=pd.to_datetime([str(y)+"-01-05" for y in YEARS])
    index=pd.MultiIndex.from_product([dates,SYMBOLS],names=["den","ticker"])
    panel={p:index.to_frame(index=False).assign(X=0.,K=0.,net=0.) for p in NAMES}
    for path in ["A","B","C","E_A","E_B","E_C"]:
        panel[path].loc[:,"X"]=.002
        panel[path].loc[:,"K"]=-.003
    a,b=[family(panel,role,21030) for role in ROLES]
    assert a==b
    assert len(a["rows"])==100 and len(mandatory())==242
    for blocks,den in [("B7",128),("B4",16)]:
        g=a["grids"][blocks]
        assert len(g["winners"])==den
        for key,r in g["rows"].items():
            floor=(8 if ":R1:" in key else 16) if den==128 else 4
            assert r["n"]==(floor if key.endswith("X") else den)
            assert floor<=r["nmax"]<=den and r["current"]==den and r["holm"]==den
    assert sum(len(v[axis]["drop"]) for v in a["rows"].values() for axis in ("Y","P"))==2400
    assert sum(len(row["U"]) for grid in a["grids"].values() for row in grid["rows"].values())==14400


@pytest.mark.parametrize("role",ROLES)
@pytest.mark.parametrize("n,p",[(20,5),(19,5),(20,4),(30,17)])
def test_minimum(n,p,role):
    x=[(SYMBOLS[j%p],DAY+pd.Timedelta(days=j),1,k,2.-k,2.-k,Fraction(2-k),(),1.,1.,Fraction(1))
       for j in range(n) for k in (0,1)]
    a=summary(x,role)
    assert a["net"]["sign"]==1 and a["net"]["stable"] and a["weight"]==n
    assert a["left"]["enough"]==(n>=20 and p>=5)
    b=summary(x[::2],role)
    assert b["weight"]==0 and b["net"]["stable"] is None and b["net"]["sign"] is None
    for metric in ("net","move"):
        for method in ("original","fresh","exact"):
            assert b[metric][method]==dict(m1=None,m2=None,D=None,sign=None,sums=["0","0"])


def test_weight_changes_sign():
    def row(q,side,result):
        return ("AFLT",DAY,q,side,float(result),float(result),Fraction(result),(),0.,0.,Fraction())
    rows=[row(1,0,10)]*10+[row(1,1,1)]+[row(2,0,-12),row(2,1,0)]
    a,b=[summary(rows,role,True) for role in ROLES]
    assert a==b and a["net"]["sign"]==-1
    assert a["net"]["boundary_left"]["all"]["mean"]>a["net"]["boundary_right"]["all"]["mean"]
    values=[1.,2.**-54,-1.]
    for role in ROLES:
        fresh,q=accumulated(values,role)
        assert fresh==0 and q>0
        z=summary([("SBER",DAY,1,0,0.,0.,q,(),0.,0.,q),("SBER",DAY,1,1,0.,0.,Fraction(),(),0.,0.,Fraction())],role)
        for axis in ("net","move"):
            assert not z[axis]["stable"] and z[axis]["sign"]==0 and z[axis]["exact"]["sign"]==1


def test_occupancy():
    f=pd.DataFrame({"ticker":["AFLT"]*4,"den":pd.bdate_range(DAY,periods=4)})
    trades=pd.DataFrame([("AFLT",DAY+76*STEP,MON+76*STEP),("AFLT",MON+pd.Timedelta(days=1)+76*STEP,pd.NaT)],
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
    for n,d in enumerate(DATES):
        for i,ticker in enumerate(SYMBOLS):
            z=dict(tests[(n+i)%17],den=d,ticker=ticker)
            for p in NAMES:
                z["free_"+p]=True
                if p=="REF":
                    continue
                z[p]=z["fill_"+p]=z["clean_"+p]=z[p.removeprefix("E_")]
                if p in controls and z[p]:
                    charges.append((p,ticker,d+76*STEP,"R1" if d.year<2019 else "R2",.5,.5,"1/2",1.,1.,"1"))
            entries.append(z)
    f=pd.DataFrame(entries)
    a,b=[support(f,role) for role in ROLES]
    assert a==b and len(a)==194 and all(r["status"]=="PASS" for r in a)
    q=pd.DataFrame(charges,columns="path ticker entry part original fresh exact move move_fresh move_exact".split())
    a,b=[match(f,q,role) for role in ROLES]
    assert a==b
    expected=[5,2,2,5,2,4]*2
    for k,data in a.items():
        n=expected[list(a).index(k)%12]
        for omit,rec in data.items():
            years=(4 if k.endswith(":R1") else 3)-int(omit.isdigit())
            count=17-int(omit in SYMBOLS)
            assert rec["weight"]==years*count*n and rec["net"]["stable"] and rec["net"]["sign"]==0
            assert rec["move"]["sign"]==0 and rec["move"]["stable"]
            assert rec["left"]["dates"]==rec["right"]["dates"]==17*years
            assert rec["left"]["papers"]==rec["right"]["papers"]==count


def test_year_is_not_a_cell_key():
    from matched_s607 import conservation
    from screen01 import PARTS
    for role in ROLES:
        rows=[("AFLT",pd.Timestamp(y,3,7),2,i,0.,0.,Fraction(),(),0.,0.,Fraction())
              for i,y in enumerate((2019,2020))]
        years=PARTS["R2"]
        tests={"all":summary(rows,role,True)}
        for yr in years:
            tests[str(yr)]=summary([r for r in rows if r[1].year!=yr],role)
        for ticker in SYMBOLS:
            tests[ticker]=summary([r for r in rows if r[0]!=ticker],role)
        conservation(tests,years)
        assert [tests[str(yr)]["weight"] for yr in years]==[0,0,1]
        tests["MTSS"]["move"]["exact"]["sums"][1]="1/10000000"
        with pytest.raises(ValueError,match="numerator lost"):
            conservation(tests,years)
