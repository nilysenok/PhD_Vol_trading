"""Small counterexamples for the S5-03 order, record and observational filters."""
from dataclasses import replace
from datetime import date
import math
from types import SimpleNamespace
import pandas as pd
import pytest
from candidate.support import Case
from capital05_money import WEIGHT
from conditional.schedule05 import address
from r05_adapter import PAPERS
from s503 import author, peer
from s503.artificial import artificial
from s503.coverage import divide, matched, sample
from s503.schema import Snapshot


def obs(n=20,k=5):
    days=pd.bdate_range('2018-03-01',periods=n*2)
    return [Case(str(d.date()),p,10,(1,1),i>=n,float(WEIGHT*.003))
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
    split=matched([replace(r,slot=30) if r.allowed else r for r in raw])
    assert split['weight']==0 and split['contrast'] is None and split['ratio'] is None
    reduced=matched([replace(r,slot=40) if r.date==raw[0].date else r for r in raw])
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


def test_visits_change_conditioning():
    signals={}
    records=[]
    for i,d in enumerate(pd.bdate_range('2015-03-02',periods=50)):
        word='MLMMM'
        if i%5==4:
            word='MMMML'
        if i%10>=5:
            word=word.translate(str.maketrans('LM','ML'))
        for p in PAPERS[:5]:
            signals[d.date(),p]=SimpleNamespace(facts=Snapshot(10,1,1,word))
            money=WEIGHT*(.0005 if i%10<5 else -.0005)
            records.append(Case(str(d.date()),p,10,(1,1),word.endswith('M'),money))
    a=divide(records,signals,'A')
    assert a['base']['common']==5 and a['base']['weight']==125
    assert a['base']['contrast']==pytest.approx(.0006)
    assert a['visits']['common']==10 and a['visits']['weight']==50
    assert a['visits']['status']=='SUPPORTED' and a['visits']['ratio']==['0','1']


def test_record_needs_each_order():
    raw=obs()
    rows=[replace(v,layers=(*v.layers,int(i%5==0))) for i,v in enumerate(raw)]
    outcome=divide(rows,{},'CP')
    assert outcome['base']['status']=='SUPPORTED'
    assert outcome['direct']['status']==outcome['reverse']['status']=='INSUFFICIENT'


def fixture(word='DHLZM',hit=True):
    d=date(2018,1,9)
    p=PAPERS[0]
    bars=list(artificial(d,10,p,word,hit))
    at=pd.Timestamp(address(d,11))
    req=SimpleNamespace(known=at,result='CLOSED')
    trade=SimpleNamespace(vhod=address(d,12),vyhod=address(d,15),cena_vhoda=102.2,rezultat=.001)
    a=author.scan(bars,d)[p]
    assert a==peer.scan(bars,d)[p]
    i=p,str(d),False
    books={k:({i:(req,trade)} if v.status=='ELIGIBLE' else {},{}) for k,v in a.decisions.items()}
    return (d,p),a,books,i,at


@pytest.mark.parametrize('busy',['AR','A'])
def test_order_both_free(busy):
    key,q,books,i,at=fixture()
    assert sample(key,q,'A',books)[0]=='DIRECT'
    books[busy][1][i[0]]=[(at.to_pydatetime()-pd.Timedelta(days=1),at.to_pydatetime())]
    assert sample(key,q,'A',books)==('PRIOR_'+busy,None)


def test_lost_control_not_reverse():
    key,q,books,i,at=fixture()
    books['AP'][0][i]=(SimpleNamespace(known=at,result='BAN'),None)
    assert sample(key,q,'A',books)==('CONTROL_BAN',None)


def test_automatic_record_does_not_cancel_order():
    key,q,books,i,at=fixture()
    f=replace(q.facts,grid='AUTO_BIN')
    updated=replace(q,facts=f)
    assert sample(key,updated,'CP',books)==('AUTO_BIN',None)
    assert sample(key,updated,'C',books)[0]=='DIRECT'
    key,q,books,i,at=fixture(hit=False)
    assert sample(key,q,'CP',books)[0]=='DECLINED'
    assert sample(key,q,'C',books)==('BASE_NO_RECORD',None)


def test_first_q_blocks_later():
    d,p=date(2018,1,9),PAPERS[0]
    earlier=list(artificial(d,10,p,'ZZZZZ',False))[:10]
    later=list(artificial(d,20,p,'DHLZM',True))[:10]
    for scan in (author.scan,peer.scan):
        assert scan(later,d)[p].decisions['C'].status=='ELIGIBLE'
        r=scan(earlier+later,d)[p]
        assert r.windows[:2]==('Q','Q') and r.facts.t==10
        assert r.decisions['C'].status=='NO_PAIR'
