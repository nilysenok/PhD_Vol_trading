"""Card and peer review examples, exact arithmetic and grid failures."""
from math import nextafter,inf
from random import Random
import pytest
from binary_s603 import solve,BRANCHES
from fractions_s603 import solve as check


def quote(c,v=1.,h=None,l=None,o=None):
    a=float(c if o is None else o)
    return a,float(max(a,c) if h is None else h),float(min(a,c) if l is None else l),float(c),float(v)


def past():
    return [(t,*quote(102,h=104,l=100)) for t in range(900,1070,10)]


def tape(changes=None):
    return [(600+10*i,*(changes or {}).get(i,quote(101))) for i in range(47)]


def compare(d,e=None):
    e=past() if e is None else e
    a,one=solve(e,d)
    b,two=check(e,d)
    assert a==b and one==two
    assert all(type(a[k])==bool for k in BRANCHES)
    return a


def test_opening():
    for o,c,k,g in [(99,99,0,True),(100,99,0,False),(99,100,6,False),(99,101,6,False)]:
        row=compare(tape({0:quote(c,o=o),6:quote(99)}))
        assert row["A"]==g and row["EARLY"]==(k==0)
        assert row["BOUNCE"] and row["j"]==k and row["gap"]==(o<100)
    assert not compare(tape({0:quote(100,o=99)}))["BOUNCE"]


@pytest.mark.parametrize("final,q",[(99,-1),(100,0),(101,1),(102,2),(103,3),
                                    (104,3),(105,-1),(nextafter(102,0),1)])
def test_end(final,q):
    for low in (99,100):
        r=compare(tape({1:quote(low),46:quote(final)}))
        assert r["quarter"]==q and r["UPPER"]==(q>=2)
        assert r["B"]==(low<100 and q>=2)
        assert r["last_only"]==(46 if low==100 and q==-1 and final==99 else -1)


@pytest.mark.parametrize("first,h,v0,v1,q,z,qs,zs",[
 (99,100.5,1,4,"501/5","399/4",0,-1),
 (99.75,100.5,4,1,"999/10","801/8",-1,0),
 (99,129,10,1,"100","209/2",0,1),
 (99,120,1,4,"527/5","103",1,0)])
def test_two_directions(first,h,v0,v1,q,z,qs,zs):
    r=compare(tape({45:quote(first,v0),46:quote(100.5,v1,h=h)}))
    assert r["BASE"] and r["distance"]=="1/8" and r["quarter"]==0 and r["j"]==45
    assert (r["q_exact"],r["z_exact"],r["q_side"],r["z_side"])==(q,z,qs,zs)
    assert r["C"]==(qs==0) and r["EQ"]==(zs==0)


def test_ties():
    x=compare(tape({45:quote(99)}))
    assert x["C"] and x["EQ"] and x["q_exact"]==x["z_exact"]=="100"
    x=compare(tape({45:quote(99),46:quote(100,v=2.**100)}))
    assert not x["C"] and not x["EQ"] and x["q_side"]==-1
    x=compare(tape({45:quote(99,h=102)}))
    assert x["BOUNCE"] and not x["BASE"]
    x=compare(tape({45:quote(99),46:quote(101,l=92)}))
    assert x["below"]==2 and not x["C"] and not x["EQ"]


def test_leap_and_first_hit():
    r=compare(tape({44:quote(99),45:quote(110),46:quote(100.5)}))
    assert r["first_q"]==r["first_z"]==r["inside"]==46
    assert r["above"]==r["middle"]==45
    assert r["q_exact"]==r["z_exact"]=="619/6"
    r=compare(tape({42:quote(99),45:quote(90),46:quote(100)}))
    assert r["j"]==42 and r["first_z"]==r["first_q"]==43 and not r["C"]
    r=compare(tape({45:quote(99),46:quote(102)}))
    assert r["middle"]==46 and r["B"]


@pytest.mark.parametrize("side",["e","d","both"])
@pytest.mark.parametrize("idx",[0,9,-1])
@pytest.mark.parametrize("gap",[True,False])
def test_bad_windows(side,idx,gap):
    e,d=past(),tape()
    for block,code in ((e,"e"),(d,"d")):
        if code==side or side=="both":
            if gap:
                block.pop(idx)
            else:
                block[idx]=(*block[idx][:-1],0.)
    r=compare(d,e)
    assert r["state"]=="NOT_READY" and not any(r[k] for k in BRANCHES)
    for name,prefix,n in (("e","e_",17),("d","",47)):
        issue=side in (name,"both")
        assert r[prefix+"missing"]==int(issue and gap)
        assert r[prefix+"zero"]==int(issue and not gap)
        assert r[prefix+"first_bad"]==(idx%n if issue else -1)


@pytest.mark.parametrize("values",[quote(101,-1),quote(0),quote(102,h=101),
                                    quote(100,v=inf),quote(99,o=float("nan"))])
@pytest.mark.parametrize("solver",[solve,check])
def test_corrupt(values,solver):
    with pytest.raises(ValueError):
        solver(past(),tape({0:values}))
    with pytest.raises(ValueError):
        solver(past(),tape()+tape())
    assert solver(tape()[30:],tape())[0]["state"]=="FLAT"


def test_fuzz():
    rng=Random(603)
    for _ in range(240):
        bars=tape({i:quote(rng.uniform(94,110),rng.uniform(.1,7)) for i in range(47)})
        r=compare(bars)
        assert r==compare([(*row[:-1],row[-1]*32) for row in bars])
