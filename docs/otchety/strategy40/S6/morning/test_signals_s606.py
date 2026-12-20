"""Both solvers must agree on every first event and every exact rational boundary."""
from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
import binary_s606, fractions_s606
from events_s606 import paper,blank,QUOTES,STEP
from fixture_s606 import bar,pattern,ZONE,DAY

OLD=DAY-pd.Timedelta(days=1)
ROLES=("author","independent")


def solve(bars,p=100.5,zone=ZONE):
    x,y=[{**blank(),**engine.solve(zone,bars,p)} for engine in (binary_s606,fractions_s606)]
    for k in x:
        assert x[k]==y[k] or pd.isna(x[k]) and pd.isna(y[k]),(k,x[k],y[k])
    return x


@pytest.mark.parametrize("n",range(1,18))
def test_templates(n):
    r=solve(pattern(n))
    if n<=8:
        assert "".join(str(int(r[k])) for k in "ABC")==f"{n-1:03b}"
        assert all(r[k] for k in ("Q","RH","T","Z","AD","BZ","CP","CF","CU"))
        assert r["j"]==r["g"]==r["u"]==3
        assert (r["k"],r["r"])==((4,5) if r["C"] else (-1,-1))
    else:
        yes,no={9:("A C","T"),10:("Z","AD"),11:("RH","Z BZ B"),12:("CP","CF"),
            13:("CF B","CU"),14:("C",""),15:("Q","Z T CP"),16:("BZ","B"),17:("C","")}[n]
        assert all(r[k] for k in yes.split()) and not any(r[k] for k in no.split())
    if n==13:
        assert r["g"]==r["j"]==8 and r["u"]<0
    if n==14:
        assert (r["u"],r["k"],r["r"])==(6,7,8)


@pytest.mark.parametrize("step",[-1,0,1])
def test_edges(step):
    x=pattern(17)
    x[4]=bar(100.625,h=113.75+step*2.**-46)
    r=solve(x)
    w=list(map(Fraction,r["trace"].split(";")))
    for i in range(4,8):
        assert w[i]==Fraction(100.625)+Fraction(step,(1<<46)*3*(i+1))
    assert r["C"]==(step>=0)
    assert (r["k"],r["r"])==((4,8) if step>=0 else (-1,-1))
    x=pattern(8)
    for lower,bound in ((False,101),(True,99)):
        if lower:
            x[:3]=[bar(98,l=97)]*3
        x[3]=bar(bound+step*2.**-46)
        z=solve(x)
        assert z["j"]==3 and z["BZ"] and z["B"]==(step==(1 if lower else -1))


def test_gap_and_recovery():
    x=pattern(8)
    x[-1]=bar(100)
    z=solve(x)
    assert z["T"] and not z["RH"]
    for n in (4,8):
        x=pattern(n)
        x[0]=bar(x[0][3],o=98.75,h=100,l=97 if n==4 else 98.75)
        assert solve(x)["A"]==(n==8)
    x=pattern(8)
    x[3:7]=[bar(100.5,h=115.5),bar(101),bar(98),bar(100.375)]
    z=solve(x)
    assert tuple(z[k] for k in "gukr")==(3,4,5,6) and z["C"]
    x=pattern(8)
    x[:3]=[bar(100.75,o=100,l=100),bar(98.5),bar(100)]
    assert tuple(solve(x)[k] for k in "gukr")==(0,0,1,2)
    for h in (112,100):
        x=[bar(99,o=100,l=98,h=h)]+[bar(v) for v in (100.5,102,94,100,100,100,100,100.75)]
        z=solve(x)
        assert z["hit"]==int(h==100) and tuple(z[k] for k in "gukr")==(1,2 if h==112 else 1,3,4)
        assert not z["T"] and z["C"]


def raw(skip=(),zero=(),extras=(),prior=OLD):
    rows=[(prior+(101+j)*STEP,*bar(x)) for j,x in enumerate(ZONE)]
    rows+=[(DAY+(60+j)*STEP,*r) for j,r in enumerate(pattern(8))]
    values=[x if j not in zero else (*x[:-1],0.) for j,x in enumerate(rows) if j not in skip]
    return pd.DataFrame(sorted(values+list(extras)),columns=["vremya",*QUOTES])


def sample(b,other=()):
    days=pd.DatetimeIndex(sorted(set(b.vremya.dt.normalize()).union(other)))
    a,z=[next(paper("AFLT",b,pd.DatetimeIndex([DAY]),days,role)) for role in ROLES]
    pd.testing.assert_series_equal(pd.Series(a[0]),pd.Series(z[0]),check_exact=True)
    assert a[1]==z[1]
    return a[0]


@pytest.mark.parametrize("i",range(15))
def test_each_slot(i):
    extra=[(OLD-pd.Timedelta(days=1)+(101+j)*STEP,*bar(x)) for j,x in enumerate(ZONE)]
    d=sample(raw(skip=[i],extras=extra))
    assert d["gaps"]==1<<i and not d["Q"]
    z=sample(raw(zero=[i]))
    assert z["zeros"] & 1<<i and z["cause"]=="volume"


def test_calendar():
    prev=DAY-pd.Timedelta(days=7)
    a=raw(prior=prev)
    assert sample(a)["A"]
    assert sample(a,[prev+pd.Timedelta(days=1)])["cause"]=="prior"
    assert sample(raw(prior=prev+pd.Timedelta(days=1)))["A"]
    x=sample(raw(extras=[(OLD+143*STEP,*bar(101)),(DAY+59*STEP,*bar(97))]))
    assert (x["old"],x["P"],x["pre"])==(100.5,101,97) and not x["C"]
    b=raw()
    for j in (69,70,100):
        c=sample(raw(extras=[(DAY+j*STEP,*bar(1024,v=0))]))
        pd.testing.assert_series_equal(pd.Series(sample(b)),pd.Series(c))
    for k in ("high","volume"):
        h=b.copy()
        h.loc[2,k]=-1
        with pytest.raises(ValueError):
            sample(h)
    with pytest.raises(ValueError):
        sample(pd.concat([b,b]))
    assert solve(pattern(8),zone=(100,)*6)["state"]=="FLAT"
    assert solve([bar(100)]*9)["state"]=="FLAT"


@pytest.mark.parametrize("n",range(60))
def test_random(n):
    rng=np.random.default_rng(n+99)
    bars=[]
    for i in range(9):
        a,b,c,d=sorted(rng.uniform(94,105,4))
        bars.append(bar(b,l=a,h=d,o=c,v=np.ldexp(float(i+1),int(rng.integers(-100,100)))))
    solve(bars)
