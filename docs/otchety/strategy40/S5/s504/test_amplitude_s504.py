from collections import Counter
from dataclasses import replace
from datetime import date
from fractions import Fraction as Q
import math
import sys
import pytest

from conditional.schedule05 import Bar, address
from r05_adapter import PAPERS
from s504 import author, peer
from s504.artificial import window, COMBOS, TARGETS

D=date(2018,1,9)
P=PAPERS[0]


def check(bars,lag=2,d=D):
    bars=list(bars)
    a=author.scan(bars,d,lag)
    b=peer.scan(bars[::-1],d,lag)
    assert a==b
    return a


def yes(result):
    return {k for k,q in result.decisions.items() if q.status=='ELIGIBLE'}


@pytest.mark.parametrize('t',[16,32])
def test_one_market(t):
    bits=Counter()
    for x,y,z in COMBOS:
        data=check(window(D,t,x,y,z))
        for p,r in data.items():
            f=r.facts
            if p not in TARGETS:
                assert not yes(r)
                continue
            assert (f.t,f.a,f.d,f.er,f.depth,f.band,f.efficiency)==(t,240000/(14*1108),10000/1108,1/9,1,2,2)
            assert (f.up1,f.down1,f.up2,f.down2)==(1,)*4
            assert (f.p1,f.n1,f.p2,f.n2)==(x,x,5-x,4-x)
            assert (f.w1,f.w2,f.h,f.l)==(8,108-y,4,y-96)
            assert (f.n,f.g1,f.g2)==(16,z*100,10000/64)
            assert f.continuous==f.mask and not f.mask&(1<<PAPERS.index(p))
            expect={'Q','T','AT','BA','CH'}
            if z==2:
                expect.add('A')
            if x<=Q(5,2):
                expect.add('BI')
            if x>=Q(5,2):
                expect.add('BN')
            if x==Q(5,2):
                expect.add('B')
            if y<100:
                expect.add('CX')
            if y>96:
                expect.add('CL')
            if y==98:
                expect.add('C')
            assert yes(r)==expect
            bits[tuple(k in expect for k in 'ABC')]+=1
    assert len(bits)==8 and bits[True,True,True]==5 and sum(bits.values())==90


def alter(rows,slot,subset,remove=False):
    for b in rows:
        if b.ticker in subset and b.time==address(D,slot):
            if remove:
                continue
            b=replace(b,volume=Q())
        yield b


@pytest.mark.parametrize('n',[0,1,8,11,12,15,16])
@pytest.mark.parametrize('remove',[False,True])
def test_panel(n,remove):
    rows=window(D,16,2,98,2)
    result=check(alter(rows,8,PAPERS[1+n:],remove))[P]
    assert result.facts.n==n
    assert ('AT' in yes(result))==(n>=12)
    assert 'Q' in yes(result)


def test_same_set():
    rows=list(window(D,16,2,98,2))
    r=check(alter(alter(rows,1,PAPERS[13:]),15,PAPERS[1:5],True))[P]
    f=r.facts
    assert [bin(a&f.m8).count('1') for a in (f.m1,f.m15)]==[12,12]
    assert f.n==8 and 'AT' not in yes(r)
    base=check(rows)[P]
    for slot in (6,14):
        changed=check(alter(rows,slot,PAPERS[5:6],True))[P]
        assert changed.decisions==base.decisions
        assert changed.facts.continuous!=changed.facts.mask and changed.facts.mask==base.facts.mask
    assert check(alter(rows,16,PAPERS[1:],True))[P]==base


def test_peer_zero():
    rows=list(window(D,16,2,98,Q(25,16)))
    base=check(rows)
    changed=check(alter(rows,8,[P]))
    for p in TARGETS:
        assert 'Q' in yes(changed[p]) and 'A' not in yes(changed[p])
        f=changed[p].facts
        assert f.g1==f.g2 and f.shrink==0
        if p==P:
            assert f.n==16 and f.g1==10000/64 and f.zero==128
            assert base[p].decisions==changed[p].decisions
        else:
            assert f.n==15 and f.g1==(108*10000)/(105*64)
            assert not f.mask&1 and f.m1&f.m15&1


def test_zero_dispersion():
    rows=list(window(D,16,2,98,1))
    pivot={b.ticker:b.close for b in rows if b.time==address(D,8)}
    def change(b):
        if b.ticker!=P and b.time==address(D,15):
            q=pivot[b.ticker]
            return replace(b,open=q,high=q,low=q,close=q)
        return b
    item=check(map(change,rows))[P]
    assert 'A' in yes(item) and item.facts.spread==0 and item.facts.same2==120
    assert item.facts.flat2==16 and item.facts.g2==0


def flat(hi,lo,q,op=Q('999.5')):
    rows=[Bar(P,address(D,i),op,Q(hi),Q(lo),op,Q(1)) for i in range(1,16)]
    return rows+[Bar(P,address(D,16),op,max(op,q),min(op,q),q,Q(1))]


@pytest.mark.parametrize('a,band',[(10,1),(15,1),(20,2),(30,3)])
def test_atr(a,band):
    low=1000-a/10
    for toward in (0.,low,math.inf):
        rows=flat(1000,str(low),Q(1001))
        rows[1]=replace(rows[1],low=Q(str(math.nextafter(low,toward))))
        item=check(rows)[P]
        expected=band+int(toward==0. and a!=10)-int(toward==math.inf and a==10)
        assert item.facts.band==expected and ('T' in yes(item))==bool(expected)
        assert item.facts.efficiency==0 and 'BA' not in yes(item)


@pytest.mark.parametrize('depth',[0,25,50,100])
def test_depth(depth):
    c=1000+depth/10
    for edge in [0.,c,math.inf]:
        v=Q(str(math.nextafter(c,edge)))
        item=check(flat(1000,999,v))[P]
        assert ('Q' in yes(item))==(v>1000)
        if v>1000:
            assert item.facts.depth==1+sum(v>k for k in (Q('1002.5'),Q(1005),Q(1010)))


def test_efficiency():
    for step,zone in ((0.,2),(1006.,3),(math.inf,3)):
        rows=flat(1010,991,Q(1011),Q(1000))
        rows[1]=replace(rows[1],close=Q(993))
        rows[-2]=replace(rows[-2],close=Q(str(math.nextafter(1006.,step))))
        item=check(rows)[P]
        assert item.facts.efficiency==zone
        if step==1006.:
            assert item.facts.er==.3


@pytest.mark.parametrize('m',[1,100])
@pytest.mark.parametrize('low',[4.,math.nextafter(4.,0.),math.nextafter(sys.float_info.max,0.),5e-324])
def test_grid(m,low):
    a=Q(str(low))
    b=Q(str(math.nextafter(low,math.inf)))
    for h,ok in ((0,False),(b-a,False),(2*(b-a),True)):
        assert author.possible(a/m,h/m,m)==peer.possible(a/m,h/m,m)==ok
    for gap,ok in [('4.500000000000001',False),('4.500000000000002',True)]:
        h=Q(gap)-Q('4.5')
        assert author.possible(Q(4,m),h/m,m)==peer.possible(Q(4,m),h/m,m)==ok


def test_first_only():
    old=list(window(D,16,2,98,2,1100))
    late=list(window(D,32,Q(5,2),98,2))
    a=check(old+late)[P]
    assert a.windows==('Q','Q') and yes(a)=={'Q'} and a.facts.t==16
    assert a.decisions==check(old)[P].decisions
    b=check(old[1:]+late)[P]
    assert b.windows==('MISSING','Q') and set('ABC')<=yes(b) and b.facts.t==32
    assert check(alter(old,4,[P]))[P].facts.zero==8
    for invalid in [old+old[:1],[replace(old[0],high=Q(1))],[replace(old[0],volume=Q(-1))]]:
        for module in (author,peer):
            with pytest.raises(ValueError):
                module.scan(invalid,D)


def test_zero_second_fall():
    rows=list(window(D,16,2,98,2))
    adjusted=[replace(b,open=Q(1103),high=max(b.high,Q(1103)),close=Q(1103))
              if b.ticker==P and address(D,10)<=b.time<=address(D,15) else b for b in rows]
    item=check(adjusted)[P]
    assert item.facts.n2==item.facts.down2==0 and set(('BA','BI','BN','B'))<=yes(item)


@pytest.mark.parametrize('day',[date(2015,1,19),date(2015,1,20)])
@pytest.mark.parametrize('gap,expected',[('4.500000000000001','EMPTY'),('4.500000000000002','OPEN')])
def test_control_grid(day,gap,expected):
    m=100 if day.day>=20 else 1
    bars=[]
    for j in range(1,17):
        high=Q('4.5') if j<=8 else Q(gap) if j<16 else Q(5)
        v=Q('4.25') if j<16 else Q(5)
        bars.append(Bar('IRAO',address(day,j),v/m,high/m,Q(4,m),v/m,Q(1)))
    item=check(bars,d=day)['IRAO']
    assert item.facts.grid==expected and yes(item)=={'Q','T','CH','CX'}


def test_g2_ten_and_steps():
    rows=list(window(D,16,2,98,2))
    for edge in [0.,100.1,math.inf]:
        price=Q(str(math.nextafter(100.1,edge)))
        def value(b):
            if b.ticker==P:
                return b
            other=PAPERS.index(b.ticker)
            # Four zero returns, six negative and six positive. Pair mean = positive magnitude.
            v=Q(100) if b.time==address(D,8) else b.close
            if b.time==address(D,1):
                v=Q(98+other)
            if b.time==address(D,15):
                v=Q(100) if other<=4 else price if other>10 else Q(200)-price
            return replace(b,open=v,high=v,low=v,close=v)
        result=check(map(value,rows))[P]
        assert result.facts.spread==1+int(edge==math.inf)
