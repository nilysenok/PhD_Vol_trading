from decimal import Decimal
from datetime import date,timedelta
from pathlib import Path
import tempfile
import numpy as np
import stage7
from stage7 import metals7 as m
from test_s3_clock7 import toy
from flow7 import s
from admit7 import clock


def source(dates):
    rows=[]
    for i,day in enumerate(dates):
        if i%7 not in (4,5):
            usd=Decimal(50+i%5)
            rows.append((day,usd,usd*2,usd*3,Decimal(50),Decimal(80+i)))
    return clock.levels(rows)


def test_common_currency():
    dates=[date(2015,1,1)+timedelta(days=i) for i in range(50)]
    arr,coverage=m.projection(source(dates),dates)
    assert coverage['pair']>0 and coverage['repeat']>0
    assert list(arr[2,6:14])==[1,1,0,1,0,0,-1,-1]
    assert arr[2,0]==1 and arr[2,14]==0 and not arr[5].any()
    assert m.delayed(arr,dates)[3,3]==2
    partial,_=m.projection(source(dates[:14]),dates[:14])
    np.testing.assert_array_equal(partial,arr[:14])


def test_covered():
    d,dates,rights=toy()
    with tempfile.TemporaryDirectory(dir=s.ROOT) as folder:
        path=Path(folder)
        evidence=m.before(314,path,source(dates),dates,d,rights)['evidence']
        for info in evidence['screens'].values():
            assert info['stats']['censored']==1
            r=info['results']['available']
            assert r['second0' if 'second0' in r else 'first0'][4]['orders_changed']==0
        with np.load(path/'normal.npz',allow_pickle=False) as z:
            assert not z['available'].all() and z['available'].any()
            assert np.array_equal(z['forecast'][~z['available'],3],z['forecast'][~z['available'],4])


def test_dates():
    d,dates,rights=toy()
    feed,_=m.projection(source(dates),dates)
    observations=m.screen7.panel(d,rights,dates,feed)[0]
    checked=m.project(observations,dates,feed)
    for row in checked:
        day=feed[dates.index(row.day)]
        assert row.x[-1]==day[0] and tuple(day[1:5])==row.x[-5:-1]
        assert len(row.z)==4 and (row.x[-1] or not any(row.z))


def test_registry():
    with stage7.context():
        assert stage7.a.manifest(314,'01')['family']=='metals'
        assert stage7.a.manifest(310,'01')['family']=='usd'
        assert len(stage7.a.manifest(314,'01')['previews'])==49
        assert stage7.a.count(314)>=179
