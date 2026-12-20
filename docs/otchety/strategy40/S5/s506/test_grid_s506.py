from fractions import Fraction as Q
import math
import sys
import pytest

from s506.grid import author, peer
from s506.test_calendar_s506 import event


def test_local_edges():
    for value,level,bit in [(100.25,'W',1),(99.75,'P',2),(100.,'U',4)]:
        i={'W':0,'P':3,'U':6}[level]
        q=event(i,edits=[(k,dict(high=value,open=99.75,close=99.75)) for k in range(7,11)])
        assert q.f.forced&bit and not q.f.local_free&bit
    q=event(6,edits=[(10,dict(high=100))])
    assert 'C' in q.decisions and not q.f.can_j
    for x in (100.5,100.25,99.75,100.):
        for v in (math.nextafter(x,0.),x,math.nextafter(x,math.inf)):
            q=event(0,edits=[(11,dict(close=v))])
            assert bool(q.f.gates11&{100.5:1,100.25:2,99.75:4,100.:8}[x])==(v>x)


@pytest.mark.parametrize('scale',[1,100])
def test_gap_class_separability(scale):
    def both(p,g,u,h,l,v,zlo,zhi):
        args=[Q(str(n)) for n in (p,g,u,h,l,v,zlo,zhi)]
        args[1]=int(args[1])
        a=author(scale,False,*args)
        assert a==peer(scale,False,*args)
        return a
    for g in (1,2):
        assert not both(10000,g,10003,10010,9990,10011,10009,10012)[0]
    assert both(10000,1,10003,10009,9990,10011,10009,10012)[0]
    for g,hi in [(1,100.1),(2,100.5)]:
        for i,v in enumerate([math.nextafter(hi,0.),hi,math.nextafter(hi,math.inf)]):
            assert both(100,g,100.05,v,99,101,99,102)[0]==(i==0)
            assert both(100,g+1,100.05,v,99,101,99,102)[0]==(i==2 and scale==1)
        neighbor=Q(str(math.nextafter(hi*scale,math.inf)))/scale
        assert both(100,g+1,100.05,neighbor,99,101,99,102)[0]
    assert both(100,2,100.05,100.2,100,101,102,102)[1:3]==(False,False)
    assert not both(100,1,100,100.2,99.99,101,102,102)[2]
    assert both(100,1,100.05,100.2,99.95,101,102,102)[1:5]==(True,True,7,0)
    assert both(100,1,100.05,100.2,99.95,101,101,102)[4]==7
    end=Q(str(sys.float_info.max))/scale
    assert not both(100,3,101,end,99,102,90,103)[0]
    assert both(100,3,101,102,99,end,90,103)[3]==0
