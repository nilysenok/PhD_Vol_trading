"""One-bar perturbations, exact rational boundaries and invented OHLCV only."""
from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
import binary_s607
import fractions_s607
from fields_s607 import BRANCHES,blank
from events_s607 import paper,QUOTES,STEP
from fixture_s607 import bar,pattern,DAY

ROLES=("author","independent")
EXPECT=["000","001","010","011","100","101","110","111","011","010","010",
        "101","101","101","110","110","111"]


def solve(bars):
    left,right=[engine.solve(bars) for engine in (binary_s607,fractions_s607)]
    assert left==right
    assert set(left)==set(blank())|{"flat","state"}
    return left


@pytest.mark.parametrize("i",range(1,18))
def test_abc(i):
    r=solve(pattern(i))
    assert "".join(str(int(r[k])) for k in "ABC")==EXPECT[i-1]
    assert r["cell"]==3 and r["Q"]
    assert Fraction(r["trace"])=={10:96,11:95}.get(i,100)


def test_separation():
    templates=[solve(pattern(i)) for i in range(1,18)]
    masks={key:tuple(r[key] for r in templates) for key in BRANCHES}
    assert len(set(masks.values()))==12
    assert [sum(v) for v in masks.values()]==[17,15,11,14,12,10,12,15,10,11,13,9]
    def candle(seq):
        return seq[0][0],max(r[1] for r in seq),min(r[2] for r in seq),seq[-1][3],sum(r[-1] for r in seq)
    assert len({candle(pattern(i)[6:14]) for i in range(1,9)})==1
    for i in (4,7):
        assert all(candle(pattern(i)[s:s+4])==candle(pattern(8)[s:s+4]) for s in (6,10))
    for k in (6,8):
        assert solve(pattern(k))["close_break"]==1
    same=pattern(8)
    same[7]=bar(104,o=100,h=106,l=100)
    assert solve(same)["AS"] and not solve(same)["A"]
    same=pattern(8)
    same[11]=bar(100,h=104)
    assert solve(same)["CO"] and not solve(same)["C"]


@pytest.mark.parametrize("h",[90,93,102,108,120,138])
@pytest.mark.parametrize("step",[-1,0,1])
def test_interval(h,step):
    bars=pattern(10)
    high=float(h) if not step or h==90 and step<0 else float(np.nextafter(h,h+step))
    bars[0]=bar(90,h=high,v=5)
    result=solve(bars)
    assert Fraction(result["trace"])==96+(Fraction(high)-90)/6
    assert result["A"]==(90<high<138)
    assert result["C"]==(102<high<120)
    assert result["AP"] and result["B"]
    if h==90 and step>0:
        assert result["W"]==96 and result["A"]


@pytest.mark.parametrize("h",[109.5,np.nextafter(110.,109.),110.,np.nextafter(110.,111.),110.5,111.,112.])
def test_equal_high(h):
    rows=pattern(8)
    rows[6]=bar(94,o=100,h=h,l=89)
    r=solve(rows)
    assert r["BL"] and r["BH"]==r["B"]==(h==110)
    assert r["close_break"]==int(h<111)-int(h>111)


@pytest.mark.parametrize("i",range(15))
def test_weight_invariance(i):
    rows=pattern(8)
    orig=solve(rows)
    rows[i]=(*rows[i][:4],1024.)
    r=solve(rows)
    assert r["B"] and r["Q"]
    if i>=6:
        assert orig==r


def test_last_boundaries():
    rows=pattern(8)
    rows[14]=bar(110,h=111)
    assert not solve(rows)["Q"]
    for first in (100,np.nextafter(100.,101.)):
        for end in (120,np.nextafter(120.,121.)):
            rows[13]=bar(first)
            rows[14]=bar(end)
            assert solve(rows)["cell"]==1+2*int(first>100)+int(end>120)
    rows[10:14]=[bar(95)]*4
    assert solve(rows)["flat"] and not solve(rows)["Q"]
    rows[10]=bar(95,h=96)
    assert solve(rows)["AP"] and not solve(rows)["A"]


def frame(rows,day=DAY):
    return pd.DataFrame([(day+STEP*(60+i),*r) for i,r in enumerate(rows)],columns=["vremya",*QUOTES])


def sample(b):
    days=pd.DatetimeIndex([DAY])
    a,z=[next(paper("AFLT",b,days,mode)) for mode in ROLES]
    pd.testing.assert_series_equal(pd.Series(a[0]),pd.Series(z[0]),check_exact=True)
    assert a[1]==z[1]
    return a[0]


@pytest.mark.parametrize("i",range(15))
def test_hole_and_zero(i):
    b=frame(pattern(8))
    r=sample(b.drop(i))
    assert not r["Q"] and r["gaps"]==1<<i
    b.loc[i,"volume"]=0.
    z=sample(b)
    assert not z["Q"] and z["zeros"]==1<<i
    b.loc[0,"volume"]=0.
    assert sample(b.drop(14))["cause"]=="volume"


def test_cutoff():
    original=sample(frame(pattern(8)))
    for i in range(15,18):
        other=sample(frame(pattern(8)+[bar(1,v=0)]*(i-14)))
        assert original==other
    b=frame(pattern(8))
    for k,v in (("volume",-1),("low",105.),("open",0.),("high",np.inf),("volume",np.nan)):
        damaged=b.copy()
        damaged.loc[0,k]=v
        with pytest.raises(ValueError):
            sample(damaged)
    with pytest.raises(ValueError):
        sample(pd.concat([b,b]))
    extra=pd.concat([frame(pattern(1),DAY-pd.Timedelta(days=1)),b]).reset_index(drop=True)
    assert sample(extra)["A"]


@pytest.mark.parametrize("seed",range(72))
def test_numerics(seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(15):
        lo,op,close,hi=sorted(rng.uniform(40,150,4))
        rows.append(bar(close,l=lo,o=op,h=hi,v=np.ldexp(float(i+1),int(rng.integers(-300,300)))))
    solve(rows)


def test_complete_event_order(monkeypatch):
    import events_s607 as ev
    slots=pd.DatetimeIndex([DAY-pd.Timedelta(days=1),DAY,DAY+pd.Timedelta(days=3)])
    monkeypatch.setattr(ev,"WEEKDAYS",slots)
    seen=[]
    for role in ROLES:
        contexts={}
        for i,sym in enumerate(ev.SYMBOLS):
            data=pd.concat([frame(pattern(i+1)),frame(pattern(9),slots[2]).drop(3)],ignore_index=True)
            contexts[sym]={"bars":data}
        result=ev.generate(role,contexts,slots[1:])
        assert result["opportunities"].columns.tolist()==ev.FIELDS
        assert result["opportunities"].Q.sum()==17
        assert result["opportunities"].groupby("den").A.sum().tolist()==[0,10,0]
        assert result["prefix"].iloc[2,4]==-1
        seen.append(result)
    for k in ("opportunities","prefix"):
        pd.testing.assert_frame_equal(seen[0][k],seen[1][k],check_exact=True)
