"""No market inputs. Fixed contrasts and support boundaries."""
import numpy as np
import pandas as pd
import pytest

from screen_s604 import YEARS,NAMES,PAIRS,family
from screen01 import SYMBOLS


def panel():
    index = pd.MultiIndex.from_product([pd.to_datetime([str(y)+"-01-05" for y in YEARS]),SYMBOLS],
                                         names=["den","ticker"])
    return {p:index.to_frame(index=False).assign(X=0.,K=0.) for p in NAMES}


def test_complete_screen():
    frames=panel()
    for arm in ("A","B","C","HA","HB","HC","E_A","E_B","E_C","E_HA","E_HB","E_HC"):
        amount=.004 if arm.removeprefix("E_") in ("A","B","C") else .002
        frames[arm].loc[:,"X"]=amount
        frames[arm].loc[:,"K"]=-amount
    a = family(frames,"author",20744)
    b = family(frames,"independent",20744)
    assert a==b
    assert len(a["rows"])==100
    for blocks,den in [("B7",128),("B4",16)]:
        g=a["grids"][blocks]
        assert len(g["winners"])==den
        for key,r in g["rows"].items():
            floor = (8 if ":R1:" in key else 16) if den==128 else 4
            assert r["n"] == (floor if key.endswith("X") else den)
            assert floor <= r["nmax"] <= den and r["current"]==den and r["holm"]==den
    assert sum(len(a["rows"][k][axis]["drop"]) for k in a["rows"] for axis in ("Y","P"))==2400
    assert sum(len(row["U"]) for grid in a["grids"].values() for row in grid["rows"].values())==14400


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
    row=a["rows"]["S6-04:B~HB:R1:X"]
    assert row["Y"]["changes"]==row["P"]["changes"]==[0]
    assert all(x==0 for x in row["Y"]["values"][4:])


@pytest.mark.parametrize("error",["extra","missing","year","duplicate","nan","invalid_key","count"])
def test_domain(error):
    data=panel()
    if error=="extra":
        data["CTRL"]=data["HI"]
    elif error=="missing":
        del data["B"]
    elif error=="year":
        data["C"]=data["C"].iloc[17:]
    elif error=="duplicate":
        data["C"].at[0,"ticker"]=SYMBOLS[1]
    elif error=="nan":
        data["A"].at[0,"K"]=np.nan
    elif error=="invalid_key":
        data["HI"].at[1,"den"]=pd.Timestamp("2014-12-31")
    with pytest.raises(ValueError):
        family(data,"author",True if error=="count" else None)


def test_disjoint_or_nested():
    assert len(set(PAIRS))==25
    assert {q for p,q in PAIRS if p=="E_A"}=={"E_Q","REF","E_HA"}
    assert {q for p,q in PAIRS if p=="HB"}=={"HI","ZB","Q"}
    assert {p for p,q in PAIRS if q=="Q"}=={"A","B","C","HA","HB","HC"}
