"""Independent arithmetic checks of S5 POWER04. All inputs are invented."""
from fractions import Fraction as F
from itertools import combinations, product
from math import inf, nextafter


def dispersion(values):
    pairs = [abs(a-b) for a,b in combinations(values,2)]
    return sum(pairs)/len(pairs)


def groups(z):
    # The same names must contribute at both endpoints.
    history = [(100,100+s*z,(100+s*z)*(64+s)/64) for s in (-1,1) for _ in range(8)]
    return tuple(dispersion([row[i+1]/row[i]-1 for row in history]) for i in (0,1))


def amplitude(c, high, low):
    assert len(c)==15 and len(high)==len(low)==14
    for j in range(14):
        assert low[j] <= min(c[j],c[j+1]) <= max(c[j],c[j+1]) <= high[j]
    return F(10000,14)*sum(h-l for h,l in zip(high,low))/max(high)


def test_s504_all_answers_same_scale_and_final():
    cases = []
    for x,y,z in product((F(2),F('2.5'),F(3)),(96,98,100),(F(1),F(2))):
        c = [1100,1100+x]+[1100]*6+[1105-x]+[1101]*6
        h = [max(a,b) for a,b in zip(c,c[1:])]
        l = [min(a,b) for a,b in zip(c,c[1:])]
        h[0],l[0] = 1104,1096
        h[7],l[7] = 1108,1000+y
        h[13] = 1101+y-96
        assert amplitude(c,h,l)==F(240000,14*1108)>10
        assert 1109>max(h)==1108
        steps = [b-a for a,b in zip(c,c[1:])]
        assert (c[-1]-c[0])/sum(map(abs,steps))==F(1,9)
        p,q = (sum(max(d,0) for d in block) for block in (steps[:7],steps[7:]))
        n,m = (sum(max(-d,0) for d in block) for block in (steps[:7],steps[7:]))
        assert p>0 and n>0 and q-m>p-n
        width = [max(a)-min(b) for a,b in ((h[:7],l[:7]),(h[7:],l[7:]))]
        assert width[0]>0 and max(h[7:])>max(h[:7])
        initial, final = groups(z)
        assert final==F(1,60) and initial==F(64,120)*2*z/100
        cases.append((initial>final, q>=p and m<n,
                      width[1]>width[0] and min(l[7:])>min(l[:7])))
    assert len(cases)==18
    assert set(cases)==set(product((False,True),repeat=3))
    assert sum(a and b and c for a,b,c in cases)==1
    assert groups(F('1.5625'))==(F(1,60),F(1,60))


def test_s504_same_headcount_different_constituents():
    left = [F(i,1000) if i<12 else None for i in range(16)]
    right = [None if i<4 else F(i,10000) for i in range(16)]
    both = [(a,b) for a,b in zip(left,right) if a is not None and b is not None]
    assert left.count(None)==right.count(None)==4
    assert len(both)==8<12
    assert dispersion(left[:12]) > dispersion(right[-12:])


def test_s504_atr_boundary_has_valid_open_and_close():
    levels = (nextafter(999.,-inf),999.,nextafter(999.,inf))
    results = [amplitude([F('999.5')]*15,[1000]*14,[F(str(x))]+[999]*13)
               for x in levels]
    assert results[0]>results[1]==10>results[2]
    assert levels[2]>999  # a close at 999 would invalidate the OHLC range


def test_s504_adjacent_decimal_prices():
    # The gap to the next shortest decimal can change across two adjacent prices.
    raw = [1000.]
    for _ in range(4):
        raw.append(nextafter(raw[-1],inf))
    for factor in (1,100):
        prices = [F(str(x))/factor for x in raw]
        lo = prices[0]
        def inner_lows(h):
            return [x for x in prices if lo<x<lo+h]
        assert not inner_lows(prices[1]-lo)
        assert inner_lows(prices[2]-lo)==[prices[1]]
        assert inner_lows(prices[4]-prices[3])==[prices[1]]


def test_s504_five_targets_can_share_one_panel():
    # Keep the entire histories of the five target stocks fixed. The other
    # twelve move in two groups. Each target is left out of its own basket.
    for z in (F(1), F('1.5625'), F(2)):
        names = [(F(0),F(1,1100))]*5
        names += [(s*z/100,F(s,64)) for s in (-1,1) for _ in range(6)]
        for i in range(5):
            basket = names[:i]+names[i+1:]
            x,y = map(dispersion,zip(*basket))
            assert len(basket)==16 and x==z/100 and y==F(1,64)
            assert (x>y)==(z==2)
