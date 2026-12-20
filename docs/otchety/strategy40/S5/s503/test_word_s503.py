from collections import Counter
from dataclasses import replace
from datetime import date, timedelta, datetime
from fractions import Fraction as Q
import itertools
import math
import sys
import pytest

from conditional.schedule05 import address
from conditional import intervals05, rights05
from r05_adapter import PAPERS
from s503 import author, peer
from s503.artificial import artificial, pattern
from s503.schema import SLOTS, PAIRS
from s503.rights import daytime,interval

D=date(2018,6,4)
P=PAPERS[0]


def session(w='DHLZM',t=10,hit=True,p=P,d=D):
    return list(artificial(d,t,p,w,hit))


def same(bars,d=D,lag=2,p=P):
    a=author.scan(bars,d,lag)
    b=peer.scan(bars[::-1],d,lag)
    assert a==b
    return a[p]


def active(q):
    return {k for k,v in q.decisions.items() if v.status=='ELIGIBLE'}


def test_exhaustive():
    totals=Counter()
    five=Counter()
    for seq in itertools.product('DLZMH',repeat=5):
        word=''.join(seq)
        b=session(word)[:10]
        w,f=author.evaluate(b,10,1,False)
        assert (w,f)==peer.window(dict(enumerate(b,1)),1,1,False) and f.word==word
        labels=author.rules(f,2)
        assert labels==peer.label(f,2)
        z={k for k,v in labels.items() if v.status=='ELIGIBLE'}
        totals.update(z)
        assert f.record and ('CP'in z)==('CQ'in z)
        for k,(x,y) in PAIRS.items():
            if x in word and y in word:
                assert (k in z)==(word.rindex(x)<word.rindex(y))
                if (k in z)!=(word.index(x)<word.index(y)):
                    totals['DIFF'+k]+=1
        for keys in ('AB','AC','BC','ABC'):
            totals[keys]+=set(keys)<=z
        totals['NONE']+=z=={'Q'}
        if len(set(word))==5:
            five[tuple(k in z for k in 'ABC')]+=1
    assert totals['Q']==3125 and totals['NONE']==1055
    assert [totals[k] for k in ('AB','AC','BC','ABC')]==[125,125,250,30]
    for k in 'ABC':
        assert totals[k]==totals[k+'R']==660 and totals[k+'P']==1320
        assert totals['DIFF'+k]==284
    assert len(five)==8 and sorted(five.values())==6*[10]+[30,30]


def test_both_records_and_rotations():
    for i in range(20):
        w,h=pattern(i)
        item=same(session(w,hit=h))
        got=active(item)
        if i>=16:
            assert got=={'Q'}
        else:
            assert item.facts.grid=='BOTH'
            assert {'AP','BP','CQ'}<=got
            assert ('CP' in got)==h
            for j,k in enumerate('ABC'):
                if k=='C' and not h:
                    assert 'C' not in got and 'CR' not in got
                else:
                    assert (k in got)==bool((i>>j)&1)


@pytest.mark.parametrize('t',SLOTS)
@pytest.mark.parametrize('lag',[2,3])
def test_clock_missing(t,lag):
    b=session(t=t)
    q=same(b,lag=lag)
    assert set('ABC')<=active(q)
    entry=q.decisions['A']
    r=daytime(D,entry)
    assert r==interval(D,entry) and r.known==address(D,t+1)
    assert r.target==r.expires==address(D,t+lag) and r.due==address(D,t+5)
    assert same(b[:10],lag=lag)==q
    if t<40:
        next_=session('MHZLD',t=t+10)[:10]
        full=same(b[:10]+next_,lag=lag)
        assert full.facts==q.facts and full.decisions==q.decisions and full.windows.count('Q')==2
        for i in range(10):
            changed=same(b[:i]+b[i+1:10]+next_,lag=lag)
            assert changed.facts.t==t+10 and active(changed)!=active(q)
    assert same(b[:9],lag=lag).facts.t==0


def test_bad_bars():
    b=session()
    for row in (b[0],replace(b[0],time=b[0].time+timedelta(seconds=1)),
                replace(b[0],volume=Q(-1)),replace(b[0],close=Q(103))):
        with pytest.raises(ValueError):
            same(b+[row])
    flat=[replace(r,low=Q(100),high=Q(100)) for r in b[:3]]+b[3:]
    assert same(flat).windows[0]=='FLAT'
    b[1]=replace(b[1],volume=Q(0))
    assert same(b).facts.zero==2
    assert same(session('MZLDH')).facts.word=='MZLDH'


@pytest.mark.parametrize('i,x,label',[(3,98,'L'),(4,100,'Z'),(5,102,'M'),(8,100,'LOW'),
                                        (8,102,'Q'),(8,102.1,'ABOVE'),(9,102,'NO_BREAK')])
def test_equalities(i,x,label):
    for j,y in enumerate([math.nextafter(x,0),x,math.nextafter(x,math.inf)]):
        b=session()
        y=Q(str(y))
        b[i]=replace(b[i],open=y,high=y,low=y,close=y)
        r=same(b)
        if j==1:
            assert (r.facts.word[i-3] if i<8 else r.windows[0])==label
        if i==9:
            assert (r.facts.t>0)==(j==2)


@pytest.mark.parametrize('m',[1,100])
@pytest.mark.parametrize('value',[100.,100.25,100.50,101.,sys.float_info.max,5e-324])
def test_finite_grid(value,m):
    mid=Q(str(value))/m
    prev=Q(str(math.nextafter(value,0)))/m
    for a,b,wanted in [(prev,mid,True),(mid,mid,False),(prev,(prev+mid)/2,False),
                       ((prev+mid)/2,mid,True)]:
        assert author.exists(a,b,m)==peer.possible(a,b,m)==wanted


@pytest.mark.parametrize('m',[1,100])
@pytest.mark.parametrize('top,expected',[(100,'AUTO_U'),(100.1,'AUTO_BIN'),(100.25,'AUTO_BIN'),
                                            (100.4,'BOTH'),(100.5,'NEVER_BIN'),(100.9,'NEVER_BIN')])
def test_bin(m,top,expected):
    a=Q(str(top))
    hit=a<Q('100.4')
    assert author.grid(Q(100),a,2,m,hit)==peer.feasible(Q(100),a,2,m,hit)==expected


def test_roles_irao_switch_and_cut():
    for d in (date(2015,1,19),date(2015,1,20),date(2021,12,30)):
        data=sum((session(t=40,p=p,d=d) for p in PAPERS),[])
        assert same(data,d=d,p='IRAO').facts.grid=='BOTH'


@pytest.mark.parametrize('at,reason,night',[(45,'CLOSED','CLOSED'),(48,'LATE_EXIT','OCCUPIED'),
                                            (None,'FORCED_OVERNIGHT','OCCUPIED')])
def test_late_sale(at,reason,night):
    d=D+timedelta(days=1)
    b=session(t=40)
    decision=same(b).decisions['A']
    own={r.time:r for r in b[:14]}
    if at:
        own[address(D,at)]=b[-1]
    if at!=None:
        own[address(D,51)]=b[-1]
    own[address(d,4)]=b[-1]
    orders=[daytime(D,decision),rights05.evening(D)]
    a=rights05.play(own,orders,address(d,5))
    c=intervals05.resolve(own,[intervals05.request(D),interval(D,decision)],address(d,5))
    assert a==c and a[orders[0]].reason==reason and a[orders[1]].reason==night


@pytest.mark.parametrize('outcome',['CENSORED','BAN','EXPIRED'])
def test_purchase_losses(outcome):
    d=date(2021,12,30)
    b=session(t=40,d=d)
    q=daytime(d,same(b,d=d).decisions['A'])
    own={q.target:replace(b[-1],forbidden=outcome=='BAN')} if outcome!='EXPIRED' else {}
    a=rights05.play(own,[q],address(d,54))
    assert a==intervals05.resolve(own,[q],address(d,54)) and a[q].reason==outcome
