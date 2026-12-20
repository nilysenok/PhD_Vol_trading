"""Independent static witnesses for 924ff05cb. No trading inputs, source imports or cash calls."""
from collections import Counter
from fractions import Fraction as F
from itertools import product, combinations
from math import nextafter
import unittest

CONTROLS = dict(A=('Q','AS','AU','AL','AP'), B=('Q','BH','BL'), C=('Q','CO','CH'))
D = ('AS','AP','BH','BL','CO','CH')


def sample(k, h0=90):
    assert 1 <= k <= 17
    x = 104 if k <= 4 else 106
    c = [94,98,x,102] if k <= 8 and k % 2 else [94,x,98,102]
    d = [96,104,101,103]
    h = 109 if k in (1,2,5,6) else 112 if k == 14 else 110
    l = {12:90,13:91}.get(k,89)
    if k == 9:
        c[0] = 96
    if k in (15,16):
        d[1:3] = [99 if k == 15 else 100,104]
    if k == 17:
        c = [106,94,102,98]
    v = {10:5,11:7}.get(k,1)
    w = ((F(h0) + 180)*v + 3*510) / (3*(v+5))
    return c,d,h,l,w


def events(c,d,h,l,w,final=111):
    q = final > 110
    a,b = min(c),max(c)
    x,y = min(d),max(d)
    s = max(a,x)<w<min(b,y)
    u,v = y<b,x>a
    signs = [(r>w)-(r<w) for r in c]
    f = signs.count(-1)==signs.count(1)==2 and d[0]<w<d[-1]
    o = all(left*right==-1 for left,right in zip(signs,signs[1:]))
    j = min(d[1:3])>w
    gates = dict(Q=True, AS=s and y-x<b-a, AU=s and u, AL=s and v,
                 AP=u and v, A=s and u and v, BH=h==110, BL=l<90,
                 B=h==110 and l<90, CO=f and o, CH=f and j, C=f and o and j)
    return {k for k,ok in gates.items() if q and ok}


def intervals(c,d):
    for i in (0,1):
        lower = max(d[0],*c[i::2])
        upper = min(*d[1:],*c[1-i::2])
        if lower < upper:
            yield lower,upper


class Path(unittest.TestCase):
    def test_examples(self):
        rows = [events(*sample(i)) for i in range(1,18)]
        self.assertEqual(Counter(k for row in rows for k in row),
                         dict(Q=17,AS=15,AU=11,AL=14,AP=12,A=10,BH=12,BL=15,B=10,CO=11,CH=13,C=9))
        self.assertEqual([sum((k in row)*n for k,n in zip("ABC",(4,2,1))) for row in rows],
                         list(range(8))+[3,2,2,5,5,5,6,6,7])
        for a,controls in CONTROLS.items():
            for control in controls:
                self.assertTrue(all(a not in r or control in r for r in rows))
        masks = {tuple(name in r for r in rows) for name in set.union(*rows)}
        self.assertEqual(len(masks),12)

    def test_boundaries(self):
        c,d,h,l,w = sample(10)
        self.assertEqual(list(intervals(c,d)),[(98,101)])
        self.assertEqual(w,96)
        for high, expect in [(90,set()),(nextafter(90.,91.),{'A'}),(93,{'A'}),(108,{'A','C'})]:
            self.assertEqual(events(*sample(10,high)) & {'A','C'}, expect)
        fine = sample(10,nextafter(90.,91.))[-1]
        self.assertTrue(fine>96 and float(fine)==96)
        for w in (98,101):
            self.assertNotIn('C',events(c,d,h,l,w))
        self.assertFalse(events(*sample(8),final=110))
        self.assertIn('B',events(*sample(8),final=nextafter(110.,111.)))

    def test_orientation(self):
        # Exhaustive with ties. Only min of the last three enters the continuation.
        for c in product(range(3),repeat=4):
            for d0,end in product(range(3),repeat=2):
                d = (d0,end,end,end)
                possible = list(intervals(c,d))
                self.assertLessEqual(len(possible),1)
                for w in (0,.5,1,1.5,2):
                    row = events(c,d,110,89,w)
                    self.assertEqual('C' in row,any(a<w<b for a,b in possible))
                    if {'C','AP'} <= row:
                        self.assertIn('A',row)
                    if 'AS' in row and 'A' not in row:
                        self.assertEqual(len(row & {'AL','AU'}),1)

    def test_disagreement_and_mass(self):
        for years in (4,3):
            values = []
            for name in D:
                right = [(yr,day,j,name[0] in r)
                         for yr,day,j in product(range(years),range(17),range(17))
                         for r in [events(*sample(1+(day+j)%17))] if name in r]
                counts = Counter((j,flag) for _,_,j,flag in right)
                mass = sum(min(counts[j,True],counts[j,False]) for j in range(17))
                for flag in (True,False):
                    self.assertEqual(len({(y,d) for y,d,_,b in right if b==flag}),17*years)
                    self.assertEqual(len({j for _,_,j,b in right if b==flag}),17)
                values.append(mass)
            self.assertEqual(values,[17*years*n for n in (5,2,2,5,2,4)])
        self.assertEqual(11*4*2*2+6+12+6*2*2*2,242)
        self.assertEqual(25*2*2+6+2*24+2*24,202)
        self.assertEqual(6*2*((1+17+4)+(1+17+3)),516)

    def test_sort_bounds(self):
        # Fixed full-day contributions. Rank removal is recomputed in each subset.
        values = sorted([5,1,-1,7,5,-2,0],reverse=True)
        for k in range(1,len(values)+1):
            for h in range(k+1):
                self.assertEqual(max(sum(v[h:]) for v in combinations(values,k)),sum(values[h:k]))
        for n in range(1,len(values)):
            m = len(values)-n
            top = F(sum(values[:n]),n)-F(sum(values[n:]),m)
            best = max(F(sum(v),n)-F(sum(values)-sum(v),m) for v in combinations(values,n))
            self.assertEqual(best,top)


if __name__ == '__main__':
    unittest.main()
