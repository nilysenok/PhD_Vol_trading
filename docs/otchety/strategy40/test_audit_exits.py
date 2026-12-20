"""Synthetic tests for the saved S2 exit and partial-sale audits."""
import numpy as np
import pytest

from audit_exits200 import deadlines
from audit_trim201 import check_row


def example():
    peer = dict(sell=154,x=110,future_bars=[53,45])
    order = dict(q=10,lot=2,o=100,x=120,trim_q=4,trim_sell=154,trim_due=154,
                 trim_price=110,trim_bars=45,trim_miss=False,future_bars=[53]*4+[8],
                 due=278,sell=278,debit=100000,trim_credit=44000,credit=116000,
                 fee_buy=50,trim_fee=22,fee_final=36,fee=108,net=15892,
                 marks=[100,105,110,115,116],future_net=np.array([5000,4978,3000,600,2364]),
                 next_net=15942)
    return order,peer


def test_trim_reduces_the_mark_on_the_day_sold():
    r,d = example()
    assert check_row(r,d,0,0).tolist()==[-50,5000,4978,3000,600,2364]
    r['future_net'][1:3] += [-43978,43978]
    with pytest.raises(ValueError,match='daily settlement'):
        check_row(r,d,0,0)


@pytest.mark.parametrize('bad',['trim_q','trim_bars','trim_price','fee_final','trim_fee',
                                'trim_sell','trim_credit','credit','net','next_net'])
def test_single_changed_value(bad):
    r,d = example()
    r[bad] += 1
    with pytest.raises(ValueError):
        check_row(r,d,0,0)


def test_missing_order_allows_carry_only():
    fields = [(k,'i8') for k in ('q','sell','due','early_due','next_bars','mark')]
    fields += [('early_miss','?'),('status','U8'),('marks','f8',(10,)),('future_bars','i2',(10,))]
    book = np.zeros(2,dtype=fields)
    book['q'],book['early_due'] = 1,51
    book['sell'] = book['due'] = [51,62]
    book['early_miss'],book['status'] = [False,True],['recover','carry']
    book['mark'][1] = book['marks'][1,0] = 100
    book['next_bars'][1] = book['future_bars'][1,0] = 8
    assert deadlines(book,197,0)==dict(fills=2,ordered=2,same=1,delayed=0,nights=1)
    book['early_miss'][0] = True
    with pytest.raises(ValueError,match='early fill'):
        deadlines(book,197,0)
