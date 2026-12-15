from datetime import date, datetime
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
import pytest
from models_v2.gl3v.gibrid import queue690 as m


def example():
    s='release,capture,availability_utc,year,rate8,count\n'
    for i in range(20):
        d=date(2014+i//4,3*(1+i%4),12)
        snap=d+m.ONE
        for j in range(2):
            for x,n in [(-1,1),(0,2),(4+j+i,2+j)]:
                s+=f'{d},{snap:%Y%m%d}102030,{snap+2*m.ONE}T00:00:00Z,{d.year+j},{x},{n}\n'
    raw=s.encode()
    return raw,m.read(raw,sha256(raw).hexdigest())


def test_read_controls():
    raw,_=example()
    with pytest.raises(ValueError,match='source'):
        m.read(raw)
    for b in [raw.replace(b'2014-03-15T',b'2014-03-14T'),raw+raw.splitlines(True)[1]]:
        with pytest.raises(ValueError):
            m.read(b,sha256(b).hexdigest())


def test_concentration():
    a,b=[-1,2],[-2,1,7]
    observed=m.bounds(a,b)
    costs=[sum((x-y)**2 for x,y in zip(a*3,p))*F(1,6)-(F(sum(a),2)-F(sum(b),3))**2
           for p in permutations(b*2)]
    assert observed==(min(costs),max(costs))
    assert m.bounds(a,[0,3])[0]==0
    assert m.stats([-1,0,0,1])[2:]==(1,0,-1)


def test_asof():
    _,x=example()
    d=min(x)
    assert m.active(x,x[d][0]) is None
    days=m.calendar(x,date(2015,1,2))['S',date(2014,12,12),None]
    assert days[-1]==date(2014,12,30)
    assert datetime(2014,12,31,9,tzinfo=m.MSK)>datetime(2014,12,31,tzinfo=m.NY)


def test_delayed():
    _,x=example()
    d,e=date(2014,12,12),date(2015,3,12)
    def shift(day):
        snap=datetime(2015,*day,tzinfo=m.UTC)
        x[d]=(snap+2*m.ONE,snap,[1,2],[0,9])
    shift((2,1))
    cal=m.calendar(x,date(2015,5,1))
    assert ('S',d,None) not in cal and ('V',e,d) in cal
    assert m.entry(x,('V',e,d),0)[0]==m.stats(x[e][2])[2]-9
    shift((3,19))
    assert ('V',e,d) not in m.calendar(x,date(2015,5,1))
    x.pop(d)
    assert not any(k=='V' and r==e for k,r,_ in m.calendar(x,date(2015,5,1)))


def test_rank():
    assert m.rank([])==0
    assert m.rank([[0,1,1],[1,1,2],[1,0,1]])==2
    assert m.rank([[1,0],[1,F(1,10**70)]])==2
    _,x=example()
    keys=[('A',d,None) for d in x]
    assert m.coverage(x,keys)['fail']>0
    assert not m.coverage(x,[])['active']


def test_full_synthetic():
    _,x=example()
    first=m.branch(x,'full',2016)
    assert len(first[0])==15
    a,b=m.branch(x,'T2019',2018)
    assert len(a)==39 and len(b)==59
    assert a[-2]['cross']==3
    for d in list(x):
        if d.year>=2017:
            x[d][2].append(10**9)
    assert m.branch(x,'full',2016)==first
    truncated={k:v for k,v in x.items() if k.year<2017}
    assert m.branch(truncated,'full',2016)==first
