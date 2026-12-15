"""Synthetic S16 guards. These tests never read any market file."""
from hashlib import sha256
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import markets573 as m

E=m.ENDS[0]


def bars(slots,day='2016-12-30'):
    t=pd.Timestamp(day)+pd.Timedelta(hours=10)+pd.to_timedelta(np.array(slots)*10,unit='m')
    return pd.DataFrame(dict(begin=t,end=t+pd.Timedelta(seconds=599),close=1.))


def test_edges():
    r=bars([-1,0,1,1.5,2,3,4,50,51])
    r.loc[2,'end']=r.begin[2]+m.STEP
    r.loc[4,'end']=r.begin[4]+m.STEP+pd.Timedelta(nanoseconds=1)
    r.loc[5,'end']=r.begin[5]
    r.loc[7,'end']=r.begin[7]+m.STEP-pd.Timedelta(nanoseconds=1)
    g=m.panel(r.iloc[::-1],E)
    np.testing.assert_array_equal(np.flatnonzero(g.iloc[0].notna()),[0,3,4,50])
    s=m.record('test',E,r,g)
    assert s['slots']==4 and s['equal']==s['adjacent']==1 and not s['first_full']
    expected=''.join('2016-12-30|'+str(i)+'|0x1.0000000000000p+0\n' for i in [0,3,4,50])
    assert s['grid_sha256']==sha256(expected.encode()).hexdigest()


@pytest.mark.parametrize('bad',[0.,-1.,np.inf,np.nan])
def test_bad_prices(bad):
    with pytest.raises(ValueError):m.panel(bars([0]).assign(close=bad),E)


def test_timestamps():
    with pytest.raises(ValueError):m.panel(bars([0,0]),E)
    for stop in ['2016-12-30 09:00','2016-12-31','2017-01-01',None]:
        with pytest.raises(ValueError):m.panel(bars([0]).assign(end=stop),E)


def test_common():
    u=bars(range(51))
    w=bars([0,1,4,6,7],'2016-12-29')
    r=bars([0,1,4,5,6],'2016-12-29')
    grids={n:m.panel(pd.concat([u,x],ignore_index=True),E)
           for n,x in zip(m.NAMES,[w,w,r])}
    a,b=m.common(E,grids)
    assert a['full_days']==1 and a['days']==2
    assert a['first_full']==a['last_full']=='2016-12-30'
    assert len(b)==51 and b[1]['days']==b[50]['days']==1
    grids[m.NAMES[1]]=m.panel(u,E)
    assert m.common(E,grids)[1][0]['days']==1


def test_empty():
    g=m.panel(bars([]),E)
    a,b=m.common(E,{n:g for n in m.NAMES})
    assert not a['last_full'] and a['days']==a['full_days']==0 and sum(x['days'] for x in b)==0


def test_prefix():
    a=bars([2,4]);b=pd.concat([a,bars([3],'2018-01-01')],ignore_index=True)
    m.nested(E,(a,m.panel(a,E)),b,m.panel(b,m.ENDS[1]))
    for changed in [b.assign(close=2.),b.assign(end=b.end-pd.Timedelta(seconds=1))]:
        with pytest.raises(AssertionError):
            m.nested(E,(a,m.panel(a,E)),changed,m.panel(changed,m.ENDS[1]))


def test_filter(monkeypatch):
    class Table:
        def to_pandas(self):return bars([0])
    def reader(path,columns,filters):
        assert columns==['begin','end','close']
        assert set(filters)=={(f,o,b) for f in ('begin','end') for o,b in (
            ('>=','2014-01-01'),('<','2017-01-01'))}
        return Table()
    monkeypatch.setattr(m.pq,'read_table',reader)
    monkeypatch.setattr(m,'BARS',m.REPO)
    monkeypatch.setattr(m,'XG',m.REPO)
    m.read(m.NAMES[0],E)
    with pytest.raises(ValueError):m.read('other',E)
    with pytest.raises(ValueError):m.grid('2016-12-30')


def test_hash_gate(monkeypatch):
    monkeypatch.setattr(m,'read',lambda n,e:bars([0,3,5]))
    _,records=m.inspect(E)
    frames={k:pd.DataFrame(v) for k,v in records.items()}
    monkeypatch.setattr(m.pd,'read_csv',lambda p,**kw:frames[p.stem].copy())
    assert len(m.grid(E))==3
    for field in ('grid_sha256','sha256_normalized'):
        before=frames['sources'].copy()
        frames['sources'].loc[0,field]='wrong'
        with pytest.raises(AssertionError):m.grid(E)
        frames['sources']=before
