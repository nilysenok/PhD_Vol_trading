from fractions import Fraction as Q

import pandas as pd
import pytest

from audit_s505 import balances, counts, support


def tapes():
    times = pd.date_range('2015-09-11 10:00', periods=9, freq='10min')
    requests,trades,shadow = [],[],[]
    fee_loss = Q(2,2001)
    for i,kind in enumerate(('FIRST','AGAIN','NIGHT')):
        known,entry,sold = times[3*i:3*i+3]
        requests.append(dict(ticker='X',kind=kind,known=known,entry=entry,
                             release=entry,exit=sold,accepted=True,
                             original_free=float(1-i*fee_loss),
                             full_need=float(i*fee_loss),full_short=i>0))
        trades.append(dict(ticker='X',vhod=entry,vyhod=sold,cena_vhoda=100,cena_vyhoda=100))
        shadow.append(dict(ticker='X',vhod=entry,buy=i==0,short=i>0,
                           before=float(1-(i>0)*fee_loss),after=float(1-fee_loss),
                           deficit=float((i>0)*fee_loss)))
    return tuple(map(pd.DataFrame,(requests,trades,shadow)))


def test_two_ledgers():
    orders,actual,limited = tapes()
    assert balances(orders,actual,limited)==dict(FIRST=1,AGAIN=1,NIGHT=1,
                                                bought=1,short=2,different=1)
    assert orders.full_need[2]==float(Q(4,2001))
    assert limited.deficit[2]==float(Q(2,2001))


@pytest.mark.parametrize('bad', ['overlap','release','full','refill','missing','duplicate'])
def test_tampering(bad):
    req,actual,limited = tapes()
    if bad=='overlap':
        req.loc[1,'known'] = req.exit[0]
    elif bad=='release':
        req.loc[0,'release'] = req.exit[0]
    elif bad=='full':
        req.loc[2,'full_need'] = limited.deficit[2]
    elif bad=='refill':
        limited.loc[2,'buy'] = True
    elif bad=='duplicate':
        actual = pd.concat([actual,actual[:1]])
    else:
        req = req.iloc[:2]
    with pytest.raises(ValueError):
        balances(req,actual,limited)


def test_matrix_tallies():
    assert counts('cash')['M']==0
    assert counts('positive')['M']==175
    assert counts('matrix')['M']==3031
    assert counts('matrix')['N']==1008
    with pytest.raises(ValueError):
        counts('R')


def test_support():
    c=dict(primary=29,extra=16,count=88,supported=88,core=40,empty=0,
           activation={k:{'1':[25,32],'2':[22,32]} for k in ('day','E_')},
           minimum_dates=68,minimum_papers=17,weights=[136]*16+[68]*72)
    support(c,'matrix')
    for bad in (dict(minimum_dates=67),dict(weights=[68]*88),dict(core=39),dict(activation={})):
        with pytest.raises(ValueError):
            support(dict(c,**bad),'matrix')
