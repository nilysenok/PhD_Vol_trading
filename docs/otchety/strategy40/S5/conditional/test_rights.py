"""Intraday and night priority on artificial order clocks."""
from dataclasses import replace
from datetime import timedelta
import random

import pytest

from conditional.intervals05 import request, resolve
from conditional.rights05 import daytime, evening, play
from conditional.schedule05 import normalize, address, Decision
from conditional.test_slots import A, D, F

NEXT = D+timedelta(days=1)


def tape(times,ban=None):
    return {t:normalize(A,t,100,101,99,100,10,tick=1,price_factor=1,forbidden=t==ban) for t in times}


def compare(times,orders,ban=None,end=None):
    horizon = end or address(NEXT,54)
    a = play(tape(times,ban),orders,horizon)
    b = resolve(tape(times,ban),list(reversed(orders)),horizon)
    assert a==b
    return a


def day(d=D):
    x = Decision('ELIGIBLE',5,5,7)
    assert daytime(d,x)==request(d,x)
    return daytime(d,x)


def night(d=D):
    assert evening(d)==request(d)
    return evening(d)


@pytest.mark.parametrize('k,out',[(6,'RESERVED'),(7,'RESERVED'),(8,'OCCUPIED'),(13,'OCCUPIED'),
                                   (14,'CLOSED')])
def test_priority(k,out):
    d,n = day(),replace(night(),known=address(D,k))
    times = [d.target,d.due,n.target,n.due]
    pair = compare(times,[d,n])
    if k==6:
        assert pair[d].reason==out and pair[n].reason=='CLOSED'
    else:
        assert pair[d].reason=='CLOSED' and pair[n].reason==out
    assert compare(times,[n])[n].reason=='CLOSED'


def test_gap_and_expired():
    d = day()
    later = replace(d,known=address(D,8),target=address(D,9),expires=address(D,9))
    n = replace(night(),known=d.target)
    out = compare([later.target,n.target,n.due],[d,later,n])
    assert [out[o].reason for o in (d,later,n)]==['EXPIRED','SPENT','RESERVED']
    n = replace(n,known=later.known)
    out = compare([later.target,n.target,n.due],[d,later,n])
    assert out[n].reason=='CLOSED' and out[later].reason=='SPENT'
    assert compare([d.target,d.due],[d],ban=d.target)[d].reason=='BAN'


def test_held_day_night_exit():
    d, next_day, n, later = day(),day(NEXT),night(),night(NEXT)
    times = [d.target,address(NEXT,1),next_day.target,next_day.due,later.target]
    out = compare(times,[d,n,next_day,later])
    assert out[d].reason=='FORCED_OVERNIGHT' and out[n].reason=='OCCUPIED'
    assert out[next_day].reason=='CLOSED' and out[later].reason=='CENSORED'
    assert compare([d.target],[d])[d].reason=='CENSORED'
    assert compare([d.target,address(D,14)],[d])[d].reason=='LATE_EXIT'


def test_night_sale_day_lock_and_day_right():
    f,d,n = night(F),day(),night()
    times = [f.target,f.due,d.target,d.due,n.target,n.due]
    seen = compare(times,[f,d,n])
    assert f.due==address(D,4)
    assert [seen[q].reason for q in (f,d,n)]==['CLOSED','CLOSED','NIGHT_LOCK']
    times.remove(f.due)
    assert compare(times,[f,d,n])[d].reason=='OCCUPIED'


def test_evening_window():
    n = night()
    assert compare([n.expires],[n])[n].reason=='EXPIRED'
    assert compare([],[n],end=n.target)[n].reason=='PENDING'
    assert compare([n.target,n.expires],[n],ban=n.target)[n].reason=='BAN'
    delayed = n.target+timedelta(minutes=30)
    assert compare([delayed,n.due],[n])[n].entry==delayed


@pytest.mark.parametrize('seed',range(8))
def test_settlement_fuzz(seed):
    rng = random.Random(seed)
    dates = [D+timedelta(days=k) for k in range(10) if k%7<5]
    times = [address(d,k) for d in dates for k in range(1,55) if rng.random()<0.45]
    orders = [r for d in dates for r in (day(d),night(d))]
    rng.shuffle(orders)
    compare(times,orders,ban=rng.choice(times),end=address(dates[-1],52))
