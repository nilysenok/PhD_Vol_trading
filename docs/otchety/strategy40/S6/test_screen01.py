"""No market inputs. Fixed contrasts and support boundaries."""
import numpy as np
import pandas as pd
import pytest

from screen01 import SYMBOLS, YEARS, NAMES, PAIRS, family, support


def panel():
    index = pd.MultiIndex.from_product([pd.to_datetime([str(y)+"-01-05" for y in YEARS]),SYMBOLS],
                                         names=["den","ticker"])
    return {p:index.to_frame(index=False).assign(X=0.,K=0.) for p in NAMES}


def test_complete_screen():
    frames=panel()
    for arm in ("A","B","C"):
        frames[arm].loc[:,"X"] = .002
        frames[arm].loc[:,"K"] = -.003
    a = family(frames,"author",20554)
    b = family(frames,"independent",20554)
    assert a==b
    assert len(a["rows"])==36
    for blocks,den in [("B7",128),("B4",16)]:
        g=a["grids"][blocks]
        assert len(g["winners"])==den
        for key,r in g["rows"].items():
            floor = (8 if ":R1:" in key else 16) if den==128 else 4
            assert r["n"] == (floor if key.endswith("X") else den)
            assert floor <= r["nmax"] <= den and r["current"]==den and r["holm"]==den
    assert sum(len(a["rows"][k][axis]["drop"]) for k in a["rows"] for axis in ("Y","P"))==864
    assert sum(len(row["U"]) for grid in a["grids"].values() for row in grid["rows"].values())==5184


def test_empty_and_ties():
    a,b = (family(panel(),role) for role in ("author","independent"))
    assert a==b
    for grid in a["grids"].values():
        assert set(grid["winners"])=={min(a["rows"])}
        for row in grid["rows"].values():
            assert row["n"]==row["nmax"]==grid["L"] and row["D"]==0 and row["current"] is None
    assert all(r["money"]=="REJECT" and r["Y"]["neff"] is None for r in a["rows"].values())


def test_changes():
    data=panel()
    data["B"].loc[0,"X"] = -0.5
    data["B"].loc[20,"X"] = .25
    a,b = (family(data,role) for role in ("author","independent"))
    assert a==b
    row=a["rows"]["S6-01:B~UB:R1:X"]
    assert row["Y"]["changes"]==row["P"]["changes"]==[0]
    assert all(x==0 for x in row["Y"]["values"][4:])


@pytest.mark.parametrize("error",["extra","missing","year","duplicate","nan","invalid_key","count"])
def test_domain(error):
    data=panel()
    if error=="extra":
        data["CTRL"]=data["N"]
    elif error=="missing":
        del data["B"]
    elif error=="year":
        data["C"]=data["C"].iloc[17:]
    elif error=="duplicate":
        data["C"].at[0,"ticker"]=SYMBOLS[1]
    elif error=="nan":
        data["A"].at[0,"K"]=np.nan
    elif error=="invalid_key":
        data["N"].at[1,"den"]=pd.Timestamp("2014-12-31")
    with pytest.raises(ValueError):
        family(data,"author",True if error=="count" else None)


def rights(days=20,n=5):
    rows=[]
    for year in (2016,2020):
        for j in range(days):
            for i,ticker in enumerate(SYMBOLS[:n]):
                r=dict(den=pd.Timestamp(year,2,j+1),ticker=ticker,state="READY")
                slot=(i+j)%5
                r.update(REF=True,N=True,RA=slot in (0,1),A=slot==0,UB=slot in (1,2,3),
                         B=slot in (0,2,3),HC=slot in (2,3),C=slot==2)
                r.update({"fill_"+p:r[p] for p in NAMES})
                rows.append(r)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("days,n,expected",[(20,5,True),(19,5,False),(20,4,False)])
def test_support(days,n,expected):
    frame=rights(days,n)
    first,second=(support(frame,r) for r in ("author","independent"))
    assert first==second and len(first)==len(PAIRS)*2*9
    assert all(r["status"]=="PASS" for r in first if r["mandatory"]) == expected


def test_support_outside_and_occupied():
    frame=rights()
    frame.loc[0,"state"]="OUTSIDE_ANCHOR"
    for p in NAMES:
        frame.loc[0,p]=frame.loc[0,"fill_"+p]=True
    frame.loc[6,"fill_A"]=False
    frame.loc[frame.B & ~frame.UB,"fill_B"]=False
    a,b=(support(frame,r) for r in ("author","independent"))
    assert a==b
    by_group = {r["group"]:r for r in a if r["center"]=="B" and r["control"]=="UB" and r["part"]=="R1"}
    assert by_group["left"]["keys"]==19 and by_group["bought_left"]["keys"]==0
    assert by_group["bought_left"]["status"]=="INSUFFICIENT"
    frame.loc[1,"A"]=False
    frame.loc[1,"fill_A"]=True
    with pytest.raises(ValueError):
        support(frame,"independent")
