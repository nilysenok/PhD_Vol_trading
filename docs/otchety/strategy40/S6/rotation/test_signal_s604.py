"""Card examples and perturbations of only the information known at 14:00."""
import math
import itertools
from decimal import Decimal,localcontext
from fractions import Fraction
from random import Random
import pytest
import binary_s604 as b
import fractions_s604 as r


def quote(c,o=None,h=None,l=None,v=1):
    return tuple(map(float,(c if o is None else o,c if h is None else h,c if l is None else l,c,v)))


def prices(replace=None):
    rows={i:quote(100 if i<12 else 99) for i in range(24)}
    rows.update({0:quote(100,l=96,h=104),1:quote(99),2:quote(101),12:quote(97),13:quote(98.5)})
    rows.update(replace or {})
    return [(i,*x) for i,x in rows.items() if x is not None]


def compare(tape):
    one,two=b.solve(tape),r.solve(tape)
    assert one==two
    assert all(type(one[k])==bool for k in b.BRANCHES)
    if one["state"]=="READY":
        assert one["HA"]==one["A"]<=one["LO"]<=one["Q"]
        assert one["HB"]==one["B"]<=one["HI"]<=one["Q"]
        assert one["HC"]==one["C"]<=one["BOX"]<=one["Q"]
        assert one["ZB"]<=one["Q"]
    return one


@pytest.mark.parametrize("a,bb,c",itertools.product((False,True),repeat=3))
def test_switches(a,bb,c):
    sample={1:quote(99,v=13 if bb else 1),14:quote(99 if a else 100,o=99,h=100,l=99),
            18:quote(99,l=98,h=99.5 if c else 99.875),20:quote(99.25),23:quote(99.75,h=99.875)}
    row=compare(prices(sample))
    assert tuple(row[x] for x in "ABC")==(a,bb,c)
    assert row["Q"] and row["k"]==13 and row["quarter"]==1
    assert row["a_high"]==14 and row["a_close"]==(-1 if a else 14)


@pytest.mark.parametrize("many", [False,True])
@pytest.mark.parametrize("heavy", [1,2])
def test_internal(many,heavy):
    high=heavy==2
    changes={20:quote(100),23:quote(101)}
    p=100+(1 if not high else -1)*(.5 if many else 1)
    changes.update({i:quote(p) for i in range(3,12 if many else 4)})
    control=compare(prices(changes))
    changes[heavy]=quote(99 if heavy==1 else 101,v=13)
    row=compare(prices(changes))
    assert row["k"]==13 and row["both_internal"] and row["quarter"]==2
    assert Fraction(row["Z"])==100+(1-2*high)*(Fraction(3,8) if many else Fraction(1,12))
    assert Fraction(row["W"])==100+(2*high-1)*(Fraction(5,16) if many else Fraction(11,24))
    assert row["HB"]==high!=row["ZB"]==control["ZB"]==control["HB"]
    assert row==compare([(*x[:-1],x[-1]*128) for x in prices(changes)])


@pytest.mark.parametrize("k", [12,13,22,23])
def test_first(k):
    changes={i:quote(97 if i<k else 98) for i in range(11 if k==12 else 12,24)}
    row=compare(prices(changes))
    assert row["k"]==k and row["LO"] and row["A"]==(k<23)
    changes[k]=quote(104)
    if k<22:
        changes[k+1]=quote(97)
    other=compare(prices(changes))
    assert other["k"]==k and other["jump"] and not other["Q"]


def test_repeated_and_confirmation_bar():
    a=compare(prices({13:quote(98,h=101),15:quote(97),16:quote(101)}))
    assert a["a_high"]==16 and a["a_close"]==16 and a["below"]==15 and not a["A"]
    assert compare(prices({13:quote(98,h=101)}))["a_high"]==-1
    d={20:quote(99),21:quote(100,h=105),22:quote(99),23:quote(101)}
    row=compare(prices(d))
    assert row["B"] and row["ZB"] and row["first_w"]==21
    assert row["cross_w"]==row["cross_z"]==2**21+2**23
    assert row["b_high"]==row["b_close"]==-1
    d[21]=quote(104)
    assert compare(prices(d))["b_close"]==21
    for test in (20,23):
        changes={20:quote(99),23:quote(100)}
        changes[test]=quote(math.nextafter(100,0) if test==23 else 100)
        assert not compare(prices(changes))["B"]


def test_box():
    cases={18:quote(99,h=100,l=98),21:quote(99,h=101),23:quote(100.5)}
    row=compare(prices(cases))
    assert row["C"] and row["BOX"]
    for override in [quote(99,h=101,l=98),quote(99,h=100,l=99)]:
        row=compare(prices({**cases,18:override}))
        assert row["BOX"] and not row["C"]
    for h in (100,math.nextafter(100,math.inf)):
        row=compare(prices({**cases,18:quote(99,l=96,h=h)}))
        assert row["BOX"]==(h==100)
    for h in (100.5,101,102):
        assert compare(prices({**cases,21:quote(99,h=h)}))["C"]


@pytest.mark.parametrize("i",range(24))
def test_grid(i):
    for changes in ({i:None},{i:quote(100,v=0)}):
        row=compare(prices(changes))
        assert row["first_bad"]==i and row["missing"]+row["zero"]==1
        assert not any(row[p] for p in b.BRANCHES)
        assert row["empty_mask"]==(1<<i if row["zero"] else 0)


def test_errors():
    assert compare([(i,*quote(42)) for i in range(24)])["state"]=="FLAT"
    for t in (prices()*2,prices()[::-1],prices()+[(24,*quote(100))],
              prices({0:quote(98,l=99)}),prices({23:quote(99,v=-1)}),prices({23:quote(math.inf)})):
        for f in (b.solve,r.solve):
            with pytest.raises(ValueError):
                f(t)


@pytest.mark.parametrize("target",[1,100,1e-40,1e148,Fraction(13,11)])
def test_residual(target):
    with localcontext() as ctx:
        ctx.prec=100
        x=Fraction(target)
        q=Decimal(x.numerator)/Decimal(x.denominator)
        boundary=q/Decimal("0.001").exp()
        for p in (float(boundary),math.nextafter(float(boundary),0),math.nextafter(float(boundary),math.inf)):
            expected=1 if Decimal(p)<boundary else -1
            assert b.margin(x,p)==r.margin(x,p)==expected
    for mod in (b,r):
        assert mod.margin(100,99.75)==1 and mod.margin(100,99.9375)==-1 and mod.margin(100,100)==-1


def test_mixed():
    rd=Random(604)
    for _ in range(512):
        seq=[]
        for i in range(24):
            o,c=[rd.uniform(.9,1.1) for _ in range(2)]
            seq.append((i,*quote(c,o,max(o,c)+.001,min(o,c)-.002,rd.uniform(.01,7))))
        compare(seq)
