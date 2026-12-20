from itertools import product
import pytest

from peer606.charges import (
    check_trade, TERMS, verify_amounts, verify_evening, compare_days, KINDS,
)
from peer606.invariants import Compare
from peer606.universe import ALL, DAY, BOOKS, JOINT


def example(buys, censored=0):
    sales = buys-censored
    sides = buys+sales
    fee = 5*sides
    gross = 50*buys
    load = 8*buys
    net = gross-fee
    xs = net-load
    row = {k:v/170000 for k,v in zip(TERMS, (gross,0,0,0,fee,load,net,xs))}
    row.update({'daily_'+k:v for k,v in row.items()})
    row.update(buys=buys,sides=sides,closed=sales,
               unit=50 if buys else '',paid=fee/buys if buys else '',
               hurdle=(fee+load)/buys if buys else '',
               breakeven=(gross-load)/sides if sides else '',
               stress1=(xs-sides)/170000,stress5=(xs-5*sides)/170000)
    return row


def books():
    rows, evenings, daily = {}, {}, {}
    for p,r in product(BOOKS,ALL):
        mult = 2 if r=='R' else 1
        day = 0 if p=='REF' else 2*mult
        night = 0 if p in DAY else (3 if p=='REF' else 1)*mult
        for g,n in zip(KINDS,(day+night,day,night,day)):
            rows[p,r,g] = example(n)
        daily[p,r] = {k:rows[p,r,'all'][k]*17 for k in TERMS}
        if p in JOINT:
            e = dict(day_buys=day,add_net=0,add_xs=0)
            for k in TERMS:
                v = rows[p,r,'DAY'][k]
                e.update({k+'_day':v,k+'_night':-v,k+'_delta':0})
            evenings[p,r] = e
    return rows,evenings,daily


def test_unit():
    check = Compare()
    d = check_trade(example(2,1),check,'two entries')
    assert d['cost']==7.5 and d['hurdle']==pytest.approx(15.5)
    assert d['limit']==pytest.approx(28.)
    assert check_trade(example(0),check,'empty')['unit'] is None


def test_full():
    rows,evening,daily = books()
    check = Compare()
    assert len(verify_amounts(rows, check))==18
    assert len(verify_evening(evening, rows, check))==9
    compare_days(rows,daily,check)
    assert check.count>5000


@pytest.mark.parametrize('bad', ['paid','hurdle','unit','breakeven','sides','closed','stress5','stress1'])
def test_bad_entry_cost(bad):
    row=example(3)
    row[bad]+=1
    with pytest.raises(ValueError):
        check_trade(row,Compare(),'wrong unit')


def test_empty_hurdle():
    row = example(0)
    row['paid']=0
    with pytest.raises(ValueError):
        check_trade(row,Compare(),'empty')


def test_mixed_clock():
    rows,evening,daily = books()
    rows['E_B','R2','all']['daily_net']+=1e-8
    with pytest.raises(ValueError):
        compare_days(rows,daily,Compare())
    with pytest.raises(ValueError):
        verify_evening(evening,rows,Compare())
