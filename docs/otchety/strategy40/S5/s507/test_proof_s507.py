"""Small hand-written ledgers. No fixture generation, inputs, oracle or book invocations."""
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from capital05_money import WEIGHT
from s507 import proof
from s507.account import accounts
from s507.artificial import series
from s507.examples import bars,stamp
from s507.test_calendar_s507 import D,D2,P,event
from s507.schema import DAY
from s507.limits import Amount
from s504.prefix import Campaign
from s504.settle import Evidence


@pytest.mark.parametrize('i',[0,6,13,16])
def test_calendar_address(i):
    data=list(bars(i+1))
    axis=pd.DatetimeIndex([b[0] for b in data])
    values=series(i,axis,(2015,),(1,))
    assert np.array_equal(values,np.array([b[1:] for b in data]))
    assert values[axis.get_loc(stamp(D,8)),0]==97


def ledger(sold):
    times=pd.to_datetime(['2018-12-28 18:20','2018-12-31 10:30',
                          '2018-12-31 11:10','2018-12-31 17:20'])
    end=times[3] if sold else pd.NaT
    tr=pd.DataFrame(dict(ticker=P,vhod=times[[0,2]],vyhod=[times[1],end],ves=WEIGHT,
                         rezultat=[-.001*WEIGHT,-(.001 if sold else .0005)*WEIGHT]))
    req=pd.DataFrame(dict(ticker=P,entry=tr.vhod,night=[True,False]))
    frame=pd.DataFrame(dict(ticker=P,den=times.normalize(),vremya=times,position=
        [WEIGHT,0.,WEIGHT,0. if sold else WEIGHT],open=97.,close=97.,div=0.))
    days=pd.DataFrame(dict(ticker=P,den=times.normalize()[[0,1]],eksp=WEIGHT,
                           komissiya=np.array([1,2+sold])*.0005*WEIGHT))
    rate=pd.DataFrame(dict(date=days.den,rate=.09))
    return dict(positions=frame,dni=days,requests=req,trades=tr,rate=rate)


@pytest.mark.parametrize('sold',[True,False])
def test_prior_night_and_day(sold):
    inputs=ledger(sold)
    night,day=accounts(inputs).values()
    assert night.rf==pytest.approx(.09*4*WEIGHT/365)
    assert day.rf==day.gross==night.gross==0.
    assert day.fee==(.001 if sold else .0005)*WEIGHT
    damaged=ledger(sold)
    damaged['dni'].loc[1,'eksp']=WEIGHT/3
    with pytest.raises(ValueError):
        accounts(damaged)
    damaged=ledger(sold)
    damaged['trades'].loc[1,'rezultat']=0.
    with pytest.raises(ValueError):
        accounts(damaged)


def test_partial_day():
    data=ledger(True)
    data['positions'].loc[0,'position']=0.
    data['trades']=data['trades'].iloc[1:]
    data['requests']=data['requests'].iloc[1:]
    data['dni']['eksp']=[0.,WEIGHT/3.]
    data['dni']['komissiya']=[0.,.001*WEIGHT]
    day,=accounts(data).values()
    assert day.rf==pytest.approx(.09*WEIGHT/365)


def test_reconcile_empty(monkeypatch):
    books={k:({}, {}, Evidence({},{}),None,{}, {}) for k in ('E_REF',*DAY,*('E_'+k for k in DAY))}
    monkeypatch.setattr(proof,'recover',lambda *_:{})
    r=proof.verify(books,'cash')
    assert r['empty']==80 and not r['supported'] and r['omissions']==1640


@pytest.mark.parametrize('n',range(1,18))
def test_ledger_keys_and_bases(n,monkeypatch):
    signals={(d,P):event(n,d) for d in (D,D2)}
    monkeypatch.setattr(proof,'recover',lambda *_:signals)
    for i,d in enumerate((D,D2)):
        assert proof.expected(n,i)==signals[d,P].decisions
    fee=.001*WEIGHT
    books={}
    for name in ('E_REF',*DAY,*('E_'+k for k in DAY)):
        orders,ev,amt,local={},{},{},{}
        for (d,p),s in signals.items():
            if name.removeprefix('E_') not in s.decisions:
                continue
            known,entry,sale=(pd.Timestamp(stamp(d,k)) for k in (7,8,45))
            o=SimpleNamespace(night=False,known=known,target=entry,expires=entry,due=sale,result='CLOSED')
            t=SimpleNamespace(vhod=entry,vyhod=sale,cena_vhoda=97.,cena_vyhoda=97.)
            orders[p,str(d),False]=o,t
            ev[p,entry]=Campaign((),b'common',0.,-fee,Fraction(-fee))
            local[p,entry]=-fee
            amt[p,entry]=Amount(0.,fee,.0001)
        books[name]=orders,{},Evidence(ev,local),None,{},amt
    assert proof.approved(books)==signals
    assert proof.sample(books,signals,'')==proof.sample(books,signals,'E_')
    k=next(iter(signals[D,P].decisions))
    books['E_'+k][0].pop((P,str(D),False))
    with pytest.raises(ValueError,match='order keys'):
        proof.approved(books)
