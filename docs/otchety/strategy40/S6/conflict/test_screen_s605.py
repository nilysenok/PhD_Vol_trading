"""No market inputs. Fixed contrasts and support boundaries."""
import numpy as np
import pandas as pd
import pytest

from screen_s605 import SYMBOLS, YEARS, NAMES, PAIRS, family, support


def panel():
    index = pd.MultiIndex.from_product([pd.to_datetime([str(y)+"-01-05" for y in YEARS]),SYMBOLS],
                                         names=["den","ticker"])
    return {p:index.to_frame(index=False).assign(X=0.,K=0.,net=0.) for p in NAMES}


def test_complete_screen():
    frames=panel()
    for arm in ("A","B","C"):
        frames[arm].loc[:,"X"] = .002
        frames[arm].loc[:,"K"] = -.003
    a = family(frames,"author",20836)
    b = family(frames,"independent",20836)
    assert a==b
    assert len(a["rows"])==76
    for blocks,den in [("B7",128),("B4",16)]:
        g=a["grids"][blocks]
        assert len(g["winners"])==den
        for key,r in g["rows"].items():
            floor = (8 if ":R1:" in key else 16) if den==128 else 4
            assert r["n"] == (floor if key.endswith("X") else den)
            assert floor <= r["nmax"] <= den and r["current"]==den and r["holm"]==den
    assert sum(len(a["rows"][k][axis]["drop"]) for k in a["rows"] for axis in ("Y","P"))==1824
    assert sum(len(row["U"]) for grid in a["grids"].values() for row in grid["rows"].values())==10944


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
    row=a["rows"]["S6-05:B~BF:R1:X"]
    assert row["Y"]["changes"]==row["P"]["changes"]==[0]
    assert all(x==0 for x in row["Y"]["values"][4:])


@pytest.mark.parametrize("error",["extra","missing","year","duplicate","nan","invalid_key","count"])
def test_domain(error):
    data=panel()
    if error=="extra":
        data["CTRL"]=data["BF"]
    elif error=="missing":
        del data["B"]
    elif error=="year":
        data["C"]=data["C"].iloc[17:]
    elif error=="duplicate":
        data["C"].at[0,"ticker"]=SYMBOLS[1]
    elif error=="nan":
        data["A"].at[0,"K"]=np.nan
    elif error=="invalid_key":
        data["BF"].at[1,"den"]=pd.Timestamp("2014-12-31")
    with pytest.raises(ValueError):
        family(data,"author",True if error=="count" else None)


def rights(days=20,n=5):
    rows = []
    for year in (2016,2020):
        for day in pd.bdate_range(f"{year}-03-01",periods=days):
            for i,ticker in enumerate(SYMBOLS[:n]):
                r = dict(den=day,ticker=ticker,state="READY",ALL=True)
                j = (i+day.day)%5
                r.update(REF=j==0,side_A=2 if j==1 else -2,side_B=2 if j==1 else -2,side_C=2 if j==1 else -2)
                for p in NAMES[2:]:
                    r[p]=j in (1,2) if p in "ABC" else j!=0
                for p in NAMES:
                    r["fill_"+p]=r["select_"+p]=r[p]
                rows.append(r)
    return pd.DataFrame(rows)


def both(frame):
    a,b = (support(frame,role) for role in ("author","independent"))
    assert a==b
    return pd.DataFrame(a)


@pytest.mark.parametrize("days,n,expected",[(20,5,True),(19,5,False),(20,4,False)])
def test_power(days,n,expected):
    result = both(rights(days,n))
    q = result[result.mandatory]
    assert len(result)==920 and len(q)==176
    assert (q.status=="PASS").all()==expected


@pytest.mark.parametrize("mode",["no_selected","blocked","empty","no_buy"])
def test_breaks(mode):
    f = rights()
    if mode=="empty":
        f = f[f.den.dt.year==2016]
    elif mode=="blocked":
        k = f.den==f.den.max()
        f.loc[k,["select_A","fill_A"]]=False
    elif mode=="no_buy":
        f["fill_A"]=False
    else:
        f["select_A"]=False
        with pytest.raises(ValueError):
            both(f)
        return
    q=both(f)
    part=q[(q.center=="A")&(q.control=="AJ")&(q.part=="R2")]
    s=part.set_index("group")
    assert s.at["bought_inside","status"]=="INSUFFICIENT"
    if mode=="blocked":
        assert s.at["bought_inside","dates"]==19 and s.at["both","dates"]==20
        assert s.at["blocked_left","dates"]==1 and s.at["changed_right","dates"]==1


def test_support_incomplete_ref():
    f=rights()
    f.loc[f.REF,"state"]="NOT_READY"
    f.loc[f.REF,["ALL","fill_ALL","select_ALL"]]=False
    q=both(f)
    r=q[(q.control=="REF")&(q.group=="incomplete")]
    assert r.dates.eq(20).all()
    assert q[(q.control=="REF")&(q.group=="ready_right")].dates.eq(0).all()
    f.loc[f.A,["AJ","select_AJ","fill_AJ"]]=False
    with pytest.raises(ValueError):
        both(f)
