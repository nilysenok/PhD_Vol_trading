"""Independent841 API table/clock statuses and helper schema, invented only."""
from datetime import date
from decimal import Decimal
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from .architecture_source import Cache
from .architecture_input_verify import same
from .architecture_input_guard import authorize,fields
from ..source_cboe_dated_close_api.core import pair
from ..source_cboe_dated_close_dev.reader import CloseRow
from models_v2.gl3v.gibrid.options_source841 import Cache as Primary


def main():
    try:authorize(SimpleNamespace(input_root_authorized=False))
    except ValueError as exc:assert str(exc)=='INDEPENDENT841_INPUT_NOT_GRANTED'
    else:raise AssertionError('default entry open')
    assert not fields()&{'Y','train_Y','train_r','rho','beta','forecasts','fit_Y'}
    rowsA=(CloseRow(date(2014,1,1),'POSITIVE_FINITE',Decimal(20),'1'*64),
        CloseRow(date(2015,1,5),'POSITIVE_FINITE',Decimal(20),'2'*64),
        CloseRow(date(2015,1,6),'SOURCE_MISSING',None,'3'*64),
        CloseRow(date(2015,1,7),'POSITIVE_FINITE',Decimal(21),'4'*64))
    rowsB=(CloseRow(date(2014,1,1),'POSITIVE_FINITE',Decimal(22),'5'*64),
        CloseRow(date(2015,1,5),'POSITIVE_FINITE',Decimal(22),'6'*64),
        CloseRow(date(2015,1,8),'POSITIVE_FINITE',Decimal(23),'7'*64))
    class Provider:
        def pair(self,s):return pair(rowsA,rowsB,s,(('VIX','a'*64),('VIX3M','b'*64)))
    axis=np.array(['2014-01-04','2015-01-07','2015-01-08','2015-01-10','2015-03-01'],dtype='datetime64[D]')
    a,b=Cache(Provider()).table(axis),Primary(Provider()).table(axis)
    assert set(a)==set(b)
    for key in a:same(a[key],b[key])
    assert a['known'].tolist()==[True,True,False,False,False]
    class Bad:
        def pair(self,s):return replace(Provider().pair(s),cutoff=s)
    try:Cache(Bad()).table(axis[:1])
    except AssertionError:pass
    else:raise AssertionError('bad sourceclock accepted')
    # Empty table has the same typed shapes as the canonical input producer.
    a,b=Cache(Provider()).table(axis[:0]),Primary(Provider()).table(axis[:0])
    for key in a:same(a[key],b[key])
    print('PASS independent841 inputAPI/clock/no-fill/unaligned/stale/partial/empty +defaultgate; actual0')


if __name__=='__main__':main()
