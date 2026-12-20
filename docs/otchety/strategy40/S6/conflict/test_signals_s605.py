"""No execution. Compare both exact arithmetic paths including diagnostic traces."""
from fractions import Fraction as Q
import math
import random
import pytest
import binary_s605 as binary
import fractions_s605 as rational
from examples_s605 import quote,tape,example,fill,pattern
from fields_s605 import BRANCHES


def get(rows):
    a=binary.solve(tape(rows))
    b=rational.solve(tape(rows))
    assert a==b
    return a[0]


@pytest.mark.parametrize("k",range(8))
def test_combinations(k):
    rows=pattern(k)
    a,b,c=k//4,k//2%2,k%2
    r=get(rows)
    assert (r["A"],r["B"],r["C"])==(a,b,c)
    assert [Q(r[f"W{i}"]) for i in [34,45,46]]==[100,Q(4648,46),Q(4754,47)]
    assert r["J"]==103-2*b
    assert all(r[k] for k in ("AD","AF","BF","BU","BJ","CF","CG"))
    expected=[(1,0),(Q(-1,5),Q(-4,5)),(Q(5,6),Q(1,6)),(Q(-11,30),Q(-19,30))][a*2+c]
    assert (Q(r["drop"])*8,Q(r["enter"])*8)==expected
    assert [Q(r["h_"+p]) for p in "ABC"]==[Q(1,4),Q(1,4),Q(3,4)]


@pytest.mark.parametrize("k,arm,ok",[(8,"A",1),(9,"B",1),(10,"C",1),(11,"AJ",1),
                                    (11,"A",0),(12,"CS",1),(12,"C",0),(13,"C",1),(16,"A",1)])
def test_examples(k,arm,ok):
    r=get(pattern(k))
    assert r[arm]==ok
    if k in (8,9,10):
        assert r["side_"+arm]==-get(example())["side_"+arm]


@pytest.mark.parametrize("c",[0,1])
def test_tie(c):
    r=get(example(c=c,end=104))
    assert r["AD"] and r["AF"] and not any(r[k] for k in ("AU","AJ","A"))


@pytest.mark.parametrize("low,first,ok",[(84,35,True),(87,-1,False)])
def test_static(low,first,ok):
    rows=example()
    fill(rows,12,33,108)
    fill(rows,34,46,105)
    rows[35]=quote(105,l=low)
    r=get(rows)
    assert r["first_A"]==first and r["A"]==ok and r["fall"]==ok
    assert Q(r["W46"])==(Q(4934,47) if ok else 105)


@pytest.mark.parametrize("i",range(34,41))
def test_six_steps(i):
    rows=pattern(16)
    if i>34:
        rows[i]=quote(105,l=100.5)
    r=get(rows)
    assert r["A"] and r["move"]==0 and r["fall"] and r["first_A"]==40+int(i>34)


@pytest.mark.parametrize("x",[False,True])
def test_transition(x):
    rows=example()
    fill(rows,35,45,104)
    if x:
        rows[35]=quote(105)
    r=get(rows)
    assert r["B"] and r["first_B"]==(35 if x else 46)
    assert (r["up_B"],r["back_B"])==(1+x,x)
    rows[46]=quote(104)
    assert not get(rows)["BF"]


@pytest.mark.parametrize("q",[.25,.75])
def test_width_controls(q):
    rows=example()
    fill(rows,23,28,100-q)
    rows[24]=quote(100-q,h=103,l=97-2*q)
    rows[29]=quote(98+6*q)
    fill(rows,30,33,100)
    r=get(rows)
    assert r["J"]==103 and r["CG"] and r["C"]==(q==.75)
    assert Q(r["old"])==q/4 and Q(r["new"])==Q(1,8)
    assert r["W34"]=="100" and (r["X46"],r["Y46"])==("104","105")


def test_outlier():
    r=get(pattern(13))
    assert r["C"] and r["out_only"] and not r["no23_c"] and not r["no23_s"]
    assert r["drop"]=="-1/4" and r["enter"]=="0"
    r=get(example())
    assert r["no23_c"] and r["no23_s"]
    rows=example()
    fill(rows,35,40,103.5)
    fill(rows,41,44,105.5)
    r=get(rows)
    assert r["CG"] and r["old"]==r["new"] and not r["CS"]


@pytest.mark.parametrize("idx",range(47))
def test_volume(idx):
    rows=example()
    rows[idx]=quote(101,0)
    a,x,_=binary.solve(tape(rows))
    assert a==get(rows) and a["state"]=="NOT_READY" and x[:2]==[[],[idx]]
    assert x[2][4]==idx and not any(a[k] for k in BRANCHES)
    rows[idx]=None
    assert get(rows)["missing"]==1


def test_window_identity():
    rows=example()
    rows[29]=quote(99,13)
    r=get(rows)
    values=binary.solve(tape(rows))[2]
    assert [line[2] for line in values[6:]]==[line[3] for line in values[:-6]]
    rows=[(*x[:-1],x[-1]*8) for x in rows]
    assert get(rows)==r


@pytest.mark.parametrize("i",range(11))
def test_random(i):
    rng=random.Random(i)
    for _ in range(10):
        rows=[quote(rng.uniform(98,102),rng.uniform(1,9),103,97) for _ in range(47)]
        r=get(rows)
        assert Q(r["old"])+Q(r["drop"])+Q(r["enter"])==Q(r["new"])


@pytest.mark.parametrize("v",[math.inf,-1.,math.nan])
def test_damage(v):
    rows=example()
    rows[12]=quote(100,v)
    for solve in (binary.solve,rational.solve):
        with pytest.raises((ValueError,RuntimeError,AssertionError)):
            solve(tape(rows))
