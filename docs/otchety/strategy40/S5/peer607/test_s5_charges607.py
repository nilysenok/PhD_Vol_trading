from decimal import Decimal as D
from itertools import product
import pytest
from peer607 import charges as c


def example(closed):
    n=2
    sides=closed+n
    fee=D(sides)*5
    pay=D(4)
    gross=D(60)
    net=gross-fee
    xs=net-pay
    row=dict.fromkeys(c.FIELDS,'0')
    row.update(buys=str(n),closed=str(closed),sides=str(sides),unit=str(gross/n),
               paid=str(fee/n),hurdle=str((fee+pay)/n),breakeven=str((gross-pay)/sides))
    for k,x in [('net',net),('fee',fee),('rf',pay),('b',gross),('xs',xs),
                ('stress1',xs-sides),('stress5',xs-5*sides)]:
        row[k]=str(x/170000)
    return row


@pytest.mark.parametrize('closed',[0,1,2])
def test_booking(closed):
    assert c.units(example(closed),c.Compare())['closed']==closed


@pytest.mark.parametrize('key',['n0','fee','b','sides','closed','unit','paid','breakeven','stress5'])
def test_impossible(key):
    row=example(2)
    row['buys' if key=='n0' else key]='0'
    with pytest.raises(AssertionError):
        c.units(row,c.Compare())


def empty():
    values={k:'0' for k in c.FIELDS}
    row=dict(values,**{'daily_'+k:'0' for k in c.FIELDS},buys='0',closed='0',sides='0',
             unit='',paid='',hurdle='',breakeven='',stress1='0',stress5='0')
    change={k+'_'+tag:'0' for k in c.FIELDS for tag in ('day','night','delta')}
    return dict(amounts={key:dict(row) for key in product(c.PATHS,c.PART,c.KINDS)},
                evening={('E_'+path,p):dict(change,day_buys='0') for path,p in product(c.DAY,c.PART)})


def test_empty():
    data=empty()
    check=c.Compare()
    out=c.verify(data,check)
    assert len(out['day'])==36 and len(out['evening'])==9 and check.peak==0
    data['evening']['E_A','R1']['net_delta']='1'
    with pytest.raises(AssertionError):
        c.verify(data,check)
