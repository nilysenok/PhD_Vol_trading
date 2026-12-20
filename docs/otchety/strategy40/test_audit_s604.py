"""Numerical witnesses for S6 04, without using any historical observations."""
from fractions import Fraction as F
from itertools import product
from math import log


def mean_levels(anchor, heavy):
    p = [100, 99, 101, anchor]+[100]*8
    weighted = F(sum(p)+12*p[heavy],24) if heavy is not None else F(sum(p),12)
    return weighted, F(sum(p),12)


def test_s604_all_eight_cases_on_a_common_final_close():
    cases = set()
    for middle, heavy, upper in product([99,100],[None,1],[99.5,99.875]):
        w,z = mean_levels(100,heavy)
        assert z==100 and w in (99.5,100)
        # (close, low, high), open equals close except at 14 where it is 99.
        path = [(v,v,v) for v in (100,97,98.5,middle,99,99,99)]
        path[3] = (middle,99,100)
        path += [(99,98,upper),(99,99,99),(99.25,99.25,99.25)]
        path += [(99,99,99),(99.5,99.5,99.875),(99.75,99.75,99.75)]
        assert all(96<=l<=c<=h<=104 for c,l,h in path)
        prices = [c for c,_,_ in path]
        start = next(i for i in range(1,len(path)) if prices[i-1]<98<=prices[i])
        assert start+11==13 and prices[-1]==99.75
        held = all(98<=v<100 for v in prices[start:])
        crossed = 98<w and prices[-4]<w<=prices[-1]
        def limits(bars):
            low,high = min(t[1] for t in bars),max(t[2] for t in bars)
            assert 0<high-low<=4
            return low,high
        early = limits(path[-6:-3])
        late = limits(path[-3:])
        shifted = all(x<y for x,y in zip(early,late))
        cases.add((held,crossed,shifted))
    assert cases==set(product((False,True),repeat=3))


def test_s604_weight_disagreement_even_with_equal_last_four_closes():
    levels = [mean_levels(99,2),mean_levels(101,1)]
    assert levels==[(100+F(11,24),100-F(1,12)),(100-F(11,24),100+F(1,12))]
    assert all(98<value<104 for pair in levels for value in pair)
    assert [(100<w<=101,100<z<=101) for w,z in levels]==[(True,False),(False,True)]


def test_s604_spend_and_unobserved_interval():
    for price, expected in [(99.75,True),(99.9375,False),(100.5,False)]:
        # Positive terms through x^3 bound exp(x) from below. Bound the
        # tail by a geometric series starting at x^4/24.
        x = F(1,1000)
        lower = 1+x+x*x/2+x**3/6
        upper = lower+x**4/24/(1-x/5)
        ratio = F(100)/F(price)
        assert (ratio>upper if expected else ratio<lower)
        pre = log(price/99)
        assert abs(pre+log(100/price)-log(100/99))<3e-16
    # An observed touch, a missing bar and a complete clear bar differ,
    # even with the same positive remaining distance at the actual entry.
    flags = [None if h is None else h<100 for h in (100.25,None,99.875)]
    assert flags==[False,None,True]


def test_s604_sale_requires_a_real_earlier_open():
    # Decision follows the close, then one full bar of latency.
    due = lambda index: 600+10*(index+2)
    assert [due(i) for i in (25,26,42)]==[14*60+30,14*60+40,17*60+20]
    def sale(opens, deadline):
        return min((v for v in opens if v>=deadline),default=None)
    for opens, result in (([1040,1050],(1040,1050)),([1070],(1070,1070)),([],(None,None))):
        assert (sale(opens,due(42)),sale(opens,1050))==result
