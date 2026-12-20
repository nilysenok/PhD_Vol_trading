"""Independent finite examples for the third S5 proposal. No historical inputs."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import inf, nextafter
import struct
import sys

import pytest


def test_last_visits():
    orders = {'A':'LM','B':'HL','C':'DL'}
    counts,changed,groups=Counter(),Counter(),Counter()
    for chars in product('DLZMH',repeat=5):
        word=''.join(chars)
        active=''
        for key,(a,b) in orders.items():
            if a not in word or b not in word:
                continue
            last=word.rindex(a)<word.rindex(b)
            assert last==(next(x for x in reversed(word) if x in (a,b))==b)
            counts[key if last else key+'R']+=1
            changed[key]+=int(last!=(word.index(a)<word.index(b)))
            if last:
                active+=key
        groups[active]+=1
    assert counts==dict.fromkeys(('A','AR','B','BR','C','CR'),660)
    assert changed==dict.fromkeys(orders,284)
    assert groups=={'':1615,'A':440,'C':315,'B':315,'BC':220,'AC':95,'AB':95,'ABC':30}


def encoded(index,scale):
    value=struct.unpack('>d',index.to_bytes(8,'big'))[0]
    return F(str(value))/scale


def realizable(lo,hi,scale):
    """Look for a finite raw price whose shortest decimal after scaling is in (lo,hi]."""
    last=0x7fefffffffffffff
    lower,upper=1,last+1
    while lower<upper:
        mid=(lower+upper)//2
        if encoded(mid,scale)<=lo:
            lower=mid+1
        else:
            upper=mid
    return lower<=last and encoded(lower,scale)<=hi


def opportunity(lo,hi,peak,scale):
    return realizable(lo,min(hi,peak),scale),realizable(max(lo,peak),hi,scale)


@pytest.mark.parametrize('scale',[1,100])
def test_record_at_depth_edges(scale):
    lo,hi=F('100.25'),F('100.5')
    assert opportunity(lo,hi,lo,scale)==(False,True)
    assert opportunity(lo,hi,hi,scale)==(True,False)
    assert opportunity(lo,hi,F('100.4'),scale)==(True,True)
    peak=F(str(nextafter(float(hi*scale),0.0)))/scale
    assert opportunity(lo,hi,peak,scale)==(True,True)
    assert not realizable(peak,(peak+hi)/2,scale)
    assert not realizable(F(str(sys.float_info.max))/scale,inf,scale)
    assert realizable(hi,inf,scale)


def test_order_at_fixed_end():
    # F=98, P=100, U=102 and Q follows positions 4..8.
    def path(seq):
        def place(x):
            return 'D' if x<98 else 'L' if x<100 else 'Z' if x==100 else 'M' if x<=102 else 'H'
        return ''.join(map(place,seq))
    assert path([100,99,100,101,100])=='ZLZMZ'
    assert path([100,99,100,101,98])=='ZLZML'
    assert path([97,103,98,102,100])=='DHLMZ'
    assert path([97,98,103,102,100])=='DLHMZ'
