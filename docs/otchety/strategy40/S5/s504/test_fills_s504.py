from dataclasses import replace
from datetime import date,timedelta
from fractions import Fraction as Q
import math
from types import SimpleNamespace
import pandas as pd
import pytest

from candidate.support import Case
from capital05_money import WEIGHT
from conditional import intervals05, rights05
from conditional.schedule05 import address
from r05_adapter import PAPERS
from s504.artificial import window
from s504.coverage import matched, sample, eligible, layers, LABELS, MONEY
from s504.rights import daytime,interval
from s504 import author, peer

D=date(2018,1,9)
P=PAPERS[0]


def signal(t=16,lag=2,d=D):
    bars=list(window(d,t,Q(5,2),98,2))
    one=author.scan(bars,d,lag)
    assert one==peer.scan(bars,d,lag)
    return bars[0],one[P]


@pytest.mark.parametrize('t',[16,32])
@pytest.mark.parametrize('lag',[2,3])
@pytest.mark.parametrize('at,day,night',[(45,'CLOSED','CLOSED'),(48,'LATE_EXIT','OCCUPIED'),
                                       (None,'FORCED_OVERNIGHT','OCCUPIED')])
def test_clock(t,lag,at,day,night):
    b,result=signal(t,lag)
    q=result.decisions['A']
    req=daytime(D,q)
    assert req==interval(D,q) and req.target==address(D,t+lag) and req.due==address(D,45)
    assert req.known==address(D,t+1)
    d=D+timedelta(days=1)
    own={req.target:b,address(d,4):b}
    if at:
        own[address(D,at)]=own[address(D,51)]=b
    orders=[req,rights05.evening(D)]
    a=rights05.play(own,orders,address(d,5))
    assert a==intervals05.resolve(own,orders[::-1],address(d,5))
    assert (a[req].reason,a[orders[1]].reason)==(day,night)


@pytest.mark.parametrize('t',[16,32])
@pytest.mark.parametrize('outcome',['CENSORED','BAN','EXPIRED'])
def test_end(t,outcome):
    d=date(2021,12,30)
    b,r=signal(t,d=d)
    q=daytime(d,r.decisions['Q'])
    own={q.target:replace(b,forbidden=outcome=='BAN')} if outcome!='EXPIRED' else {}
    a=rights05.play(own,[q],address(d,54))
    assert a==intervals05.resolve(own,[q],address(d,54)) and a[q].reason==outcome


def test_first_exclusive():
    bars=list(window(D,16,2,98,1))+list(window(D,32,Q(5,2),98,2))
    for lag in (2,3):
        q=author.scan(bars,D,lag)[P]
        assert q==peer.scan(bars,D,lag)[P] and q.windows==('Q','Q')
        assert q.decisions['B'].status!='ELIGIBLE'
        day=daytime(D,q.decisions['Q'])
        old=rights05.evening(D-timedelta(days=1))
        for why in ('EXPIRED','BAN','OCCUPIED'):
            own={address(D,32+lag):bars[0],address(D,45):bars[0]}
            orders=[day]
            if why=='OCCUPIED':
                orders.insert(0,old)
                own[old.target]=bars[0]
            if why!='EXPIRED':
                own[day.target]=replace(bars[0],forbidden=why=='BAN')
            actual=rights05.play(own,orders,address(D,54))
            assert actual==intervals05.resolve(own,orders,address(D,54))
            assert actual[day].reason==why and actual[day].entry is None


def obs(n=20,k=5):
    days=pd.bdate_range('2018-03-01',periods=n*2)
    return [Case(str(d.date()),p,16,(1,1),i>=n,float(WEIGHT*.003))
            for i,d in enumerate(days) for p in PAPERS[:k]]


@pytest.mark.parametrize('n,k,passes',[(19,5,False),(20,4,False),(20,5,True)])
def test_threshold(n,k,passes):
    raw=obs(n,k)
    outcome=matched(raw)
    assert (outcome['status']=='SUPPORTED')==passes and outcome['ratio']==['0','1']
    assert matched(list(reversed(raw)))==outcome


def test_new_join():
    raw=obs()
    assert matched(raw)['weight']==100
    split=matched([replace(r,slot=32) if r.allowed else r for r in raw])
    assert split['weight']==0 and split['contrast'] is None and split['ratio'] is None
    assert matched([])['ratio'] is None and matched(raw[:100])['sign'] is None
    reduced=matched([replace(r,slot=32) if r.date==raw[0].date else r for r in raw])
    assert reduced['weight']==95 and reduced['status']=='INSUFFICIENT'
    for k in (0,1,7,11,45):
        with pytest.raises(ValueError):
            matched([replace(raw[0],slot=k)])
    with pytest.raises(ValueError):
        matched(raw+[raw[0]])
    with pytest.raises(ValueError):
        matched(raw+[replace(raw[0],date='2019-01-03')])


def test_ratio_sign():
    rows=obs()
    x=rows[-1]
    for sign,edge in ((1,math.inf),(-1,0)):
        moved=rows[:-1]+[replace(x,money=math.nextafter(x.money,edge))]
        result=matched(moved)
        assert result['sign']==sign and 0<abs(result['contrast'])<1e-18
        mirror=matched([replace(z,allowed=not z.allowed) for z in moved])
        assert mirror['sign']==-sign and mirror['contrast']==-result['contrast']
    uneven=[replace(x,layers=(i%2,),money=float((.002 if i%2 else -.001) if x.allowed else 0))
            for i,x in enumerate(rows)]
    assert matched(uneven)['sign']==1
    assert matched([q for i,q in enumerate(uneven) if i<110 or i%2==0])['sign']==-1


def test_layers():
    _,s=signal()
    f=s.facts
    assert len(set(LABELS))==25 and len(set(MONEY))==31
    for k in LABELS:
        assert not eligible(f,k)
    assert layers(f,'T')==layers(replace(f,band=0),'T')==(1,)
    assert layers(f,'B')==layers(replace(f,band=1),'B')
    assert layers(f,'B_atr')!=layers(replace(f,band=1),'B_atr')
    assert layers(f,'B_down')!=layers(replace(f,down1=0,down2=2),'B_down')
    assert layers(f,'B_up')!=layers(replace(f,up1=2,up2=0),'B_up')
    assert eligible(replace(f,grid='EMPTY'),'B_C')=='GRID_EDGE'
    assert eligible(replace(f,spread=0),'A_B')=='SPREAD_EDGE'
    assert eligible(replace(f,continuous=0),'A_grid')=='PARTIAL_PREFIX'
    assert eligible(replace(f,continuous=0),'A')==''
    assert eligible(replace(f,down1=0),'B_acc')=='NO_SWING'


def test_paired_fills():
    _,s=signal()
    when=pd.Timestamp(address(D,17))
    d,p=D,P
    ident=p,d.isoformat(),False
    order=SimpleNamespace(known=when,target=address(d,18))
    trade=SimpleNamespace(vhod=address(d,18),vyhod=address(d,45),cena_vhoda=1110.,rezultat=.001)
    books={k:({ident:(order,trade)},{}) for k in s.decisions}
    assert sample((d,p),s,'B_acc',books)[0]=='ACCEPT'
    assert sample((d,p),s,'A_B',books)==('BOTH',None)
    books['B'][1][p]=[(address(d,1),address(d,17))]
    assert sample((d,p),s,'B',books)==('PRIOR_B',None)
    books['B'][1].clear()
    books['B'][0][ident]=(order,None)
    with pytest.raises(ValueError,match='missed fill'):
        sample((d,p),s,'B',books)
