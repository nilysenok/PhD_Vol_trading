"""Card examples and off-boundary comparisons, no outside data."""
import math
import random

import pytest

from binary_s602 import solve,BRANCHES
from fractions_s602 import solve as check


def quote(c,v=1.,l=None,h=None):
    return float(c),float(h if h is not None else c),float(l if l is not None else c),float(c),float(v)


def tape(middle=None,late=None):
    morning = [quote(99,l=96,h=100)]*12
    quotes = morning+([99]*18 if middle is None else middle)+([99]*8+[101]*9 if late is None else late)
    assert len(quotes)==47
    return [(600+10*i,*(x if isinstance(x,tuple) else quote(x))) for i,x in enumerate(quotes)]


def compare(rows):
    a,evidence = solve(rows)
    b,independent = check(rows)
    assert a==b
    assert evidence==independent
    assert all(type(a[k])==bool for k in BRANCHES)
    return a


def test_median():
    a = compare(tape([99]*9+[101]*9))
    assert a["A"] and a["MA"] and a["votes"]==9 and a["vote9"]==46 and a["last_vote"]
    for m in ([99]*8+[101]*10,[99]*9+[102]*9,[99]*9+[math.nextafter(101,102)]*9):
        x = compare(tape(m))
        assert not x["A"] and x["MA"]
    a = compare(tape(late=[99]*9+[101]*8))
    assert a["N"] and not a["MA"] and a["votes"]==8 and a["vote9"]==-1
    a = compare(tape(late=[101]*10+[100]*6+[101]))
    assert a["A"] and a["vote9"]==38 and not a["last_vote"]
    a = compare(tape(late=[101]*16+[100]))
    assert {k for k in BRANCHES if a[k]}=={"ALL"}


@pytest.mark.parametrize("win",[False,True])
def test_weight(win):
    late = [99]*9+[quote(101,2)]*8 if win else [quote(99,2)]*8+[101]*9
    a = compare(tape(late=late))
    assert a["BT"]==a["BZ"]==win and a["TT"]==a["TZ"]!=win
    scaled = [(t,o,h,l,c,v*32) for t,o,h,l,c,v in tape(late=late)]
    assert compare(scaled)==a


def test_ties_and_fragmentation():
    a = compare(tape([quote(99,101)]*9+[quote(101,99)]*9))
    for k in ("TT_M","TZ_M","BT_M","BZ_M"):
        assert a[k]==0 and a[k+"_ties"]==2
    b = compare(tape(late=[99]*7+[101]*5+[103]*5))
    assert b["MA"] and not any(b[k] for k in ("TT","TZ","BT","BZ"))
    assert b["BT_L"]==0 and 5*(101+103)>7*99


def test_placement_only():
    low = quote(101,l=96)
    high = quote(99,h=105)
    for row,t,z in ((low,False,True),(high,True,False)):
        order = tape(late=[row]*16+[101])
        a = compare(order)
        assert a["BT"]==a["TT"]==t and a["BZ"]==a["TZ"]==z
    assert solve(tape(late=[low]*17))[1][-1]==(46,0,1,"298/3")
    for p,j in [(100,0),(math.nextafter(100,101),1),(102,1),(math.nextafter(102,103),2),
                (98,-1),(math.nextafter(98,99),0),(96,-2)]:
        a = compare(tape(late=[p]*16+[101]))
        assert a["TT_L"]==a["TZ_L"]==a["BT_L"]==a["BZ_L"]==j
    assert solve(tape(late=[quote(101,l=98)]*17))[1][-1]==(46,0,1,"100")


def test_reclaim():
    m = [quote(101,h=103),quote(100,h=105),110,99]+[100]*14
    for p,pass_ in [(103,False),(math.nextafter(103,104),True)]:
        a = compare(tape(m,[99]*16+[p]))
        assert (a["i"],a["k"],a["last"],a["up"],a["E"])==(12,13,46,3,103)
        assert a["RC"] and a["C"]==pass_
    b = compare(tape(late=[99]*14+[101,100,102]))
    assert b["i"]==44 and b["k"]==45 and b["C"]
    for prices,k in (([101]*17,-1),([99]*16+[101],-1),([101]*16+[100],46),
                     ([quote(100,l=96,h=103)]*17,-1)):
        c = compare(tape(late=prices))
        assert not c["RC"] and not c["C"] and c["k"]==k


@pytest.mark.parametrize("slot",range(47))
def test_grid(slot):
    t = tape()
    omitted = t[:slot]+t[slot+1:]
    zero = t.copy()
    zero[slot] = (*zero[slot][:-1],0.)
    for raw,missing in ((omitted,1),(zero,0)):
        a = compare(raw)
        assert a["missing"]==missing and a["zero"]==1-missing
        assert a["first_bad"]==slot and a["state"]=="NOT_READY"
        assert not any(a[k] for k in BRANCHES)


def test_partial_or_flat():
    nonstandard = tape()[:44]+[(1041,*quote(105))]
    assert compare(nonstandard)["missing"]==3
    assert compare([])["missing"]==47
    flat = [(600+i*10,*quote(99)) for i in range(12)]+tape()[12:]
    assert compare(flat)["state"]=="FLAT"


@pytest.mark.parametrize("fault",[(600,*quote(99,-1)),(600,*quote(99,l=103)),
                                   (600,*quote(103,h=102)),(606,*quote(100)),
                                   (600,*quote(math.inf)),(600,*quote(99,math.nan)),
                                   (600,*quote(0)),(610,*quote(101))])
def test_invalid(fault):
    for call in (solve,check):
        with pytest.raises(ValueError):
            call([fault]+tape()[1:])


def test_random_pair():
    rng = random.Random(20261220)
    votes = set()
    for _ in range(256):
        prices = []
        for j in range(35):
            price = rng.uniform(94,106)
            prices.append(quote(price,rng.uniform(1,1e9),price-rng.random(),price+rng.random()))
        a = compare(tape(prices[:18],prices[18:]))
        votes.add((a["BT"],a["TT"]))
    assert len(votes)==4
