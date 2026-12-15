from itertools import product
from fractions import Fraction
import numpy as np
from models_v2.gl3v.gibrid import queue754 as r


def test_tree():
    rate=[(1,3),(2,5),(1,2)]
    tags=np.eye(3,dtype=int).tolist()
    for h,(values,tail,den) in r.probability([0,1,2],rate,tags,(1,2,3)).items():
        expected=[Fraction(0)]*4
        for seq in product((0,1),repeat=3):
            mass=Fraction(1)
            for x,(a,b) in zip(seq,rate):
                mass*=Fraction(a if x else b-a,b)
            pos=np.flatnonzero(seq)
            j=pos[h-1] if len(pos)>=h else 3
            expected[j]+=mass
        assert [Fraction(v,den) for v in values+[tail]]==expected


def test_empirical():
    day=int(np.datetime64('2015-07-02','D').astype(int))
    s=np.array([day])
    old=np.array([day-3,day-2])
    np.testing.assert_array_equal(r.empirical(s,old,1,None),[[0.,1.,0.]])
    assert r.empirical(s,old,2,None) is None


def test_no_future():
    days=[np.arange(16000+i%2,16100) for i in range(17)]
    future=[np.r_[a,np.arange(16100+i%3,16200,2)] for i,a in enumerate(days)]
    s=np.arange(16100,16106)
    # The first holiday precedes s+22. Extend through the May window.
    s=np.r_[s,np.arange(16188,16194)]
    first=r.issue(days,s,16100)[1]
    other=r.issue(future,s,16100)[1]
    for h in r.c.H:
        assert first[h].shape==(5,len(s),17,3)
        np.testing.assert_array_equal(first[h],other[h])
        assert first[h].min()>=0 and first[h].sum(-1).max()<=1.+1.e-14
    assert (first[22][3]!=first[22][4]).any()


def test_direction():
    x=np.array([.3,.1,.2])
    y=np.array([1.,0.,0.])
    assert abs(sum(r.centered(x,i) for i in range(3)))<1.e-14
    z,q=r.losses(x,y,0)
    assert abs(z-.49)<1.e-14 and abs(q-.85**2)<1.e-14


def test_year():
    days=np.array(['2010-12-30','2010-12-31','2011-01-03'],dtype='datetime64[D]').astype(int)
    np.testing.assert_array_equal(r.marks(days),np.eye(3))


def test_exact_share():
    old=[np.arange(16000+i%2,16100) for i in range(17)]
    pi,w,h=r.c.laws(old,16100)
    for count,j in [(100,0),(99,1)]:
        for mode,expected in [('W',w*pi[j]),('U',h),('H',h*pi[j])]:
            rate=r.rates(old,16100,mode,count)
            np.testing.assert_allclose([a/b for a,b in rate],expected,atol=2.e-16,rtol=1.e-15)
