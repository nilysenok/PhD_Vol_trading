from datetime import date, datetime, timedelta
from decimal import Decimal
import json
import pytest
import research_clock as c

DAY=date(2018,1,1)


@pytest.mark.parametrize('f,n',[('ruonia',1),('ust',2),('bls',2)])
@pytest.mark.parametrize('extra',[True,False])
def test_first_day(f,n,extra):
    cut=DAY+timedelta(days=n+extra)
    marker=(DAY,DAY-timedelta(days=1),23,None)
    view=c.history(f,[marker,(cut,100)])
    assert view(cut,extra)==(marker,)
    assert view(cut-timedelta(days=1),extra)==()
    assert c.history(f,[marker,(cut,-500)])(cut,extra)==view(cut,extra)


@pytest.mark.parametrize('bad',[date(2014,12,31),date(2021,12,31),datetime(2017,1,1),'2016-01-01'])
def test_scope(bad):
    with pytest.raises(ValueError):
        c.history('ust',[(DAY,1)])(bad)
    with pytest.raises(ValueError):
        c.history('ust',[(bad,1)])


@pytest.mark.parametrize('lag',[None,0,1,-1,2.0])
def test_flag(lag):
    with pytest.raises(ValueError):
        c.history('bls',[(DAY,1)])(DAY,lag)


def test_order():
    with pytest.raises(ValueError):
        c.history('ruonia',[(DAY,1),(DAY,2)])
    with pytest.raises(ValueError):
        c.history('other',[(DAY,1)])


def test_notice():
    assert c.notices(b'day\n2016-01-01\n2016-01-29\n')==[(date(2016,1,1),date(2016,1,29))]
    with pytest.raises(ValueError):
        c.notices(b'day\n2016-01-01\n2016-01-28\n2016-01-29\n')


def test_missing():
    raw=b"""<a><Ruonia><ro><D0>2017-12-29</D0><ruo>9.2</ruo><vol>2</vol></ro>
    <ro><D0>2017-12-30</D0><DateUpdate>2018-01-01T10:00:00+03:00</DateUpdate><ruo>9.2</ruo></ro>
    </Ruonia></a>"""
    assert c.rates(raw)==[(DAY,date(2017,12,30),Decimal('9.2'),None)]
    with pytest.raises(ValueError):
        c.rates(raw.replace(b'</ro>\n    </Ruonia>',b'<vol>0</vol></ro>\n    </Ruonia>'))


def test_partition():
    row=dict(auction_date='2018-01-01',announcemt_date='2017-12-28',security_type='Note',
             security_term='3-Year',inflation_index_security='No',bid_to_cover_ratio='1.72',
             offering_amt='11',comp_accepted='10',primary_dealer_accepted='3',direct_bidder_accepted='2',
             indirect_bidder_accepted='5')
    def data():
        return json.dumps(dict(data=[row])).encode()
    assert c.auctions(data())==[(DAY,3,Decimal('1.72'),11,10,3,2,5)]
    row['comp_accepted']='11'
    with pytest.raises(ValueError):
        c.auctions(data())


@pytest.mark.parametrize('replies',[(False,),(1,),(True,False),(True,0),(True,True)])
def test_mock_gate(tmp_path,monkeypatch,replies):
    calls=[]
    raw=('day\n'+'\n'.join(str(c.FIRST+timedelta(days=28*k)) for k in range(84))).encode()
    path=tmp_path/'bls_calendar.csv'
    path.write_bytes(raw)
    monkeypatch.setattr(c,'HERE',tmp_path.resolve())
    monkeypatch.setitem(c.PINS,'bls',{path.name:c.sha256(raw).hexdigest()})
    def check(spec):
        calls.append(spec.copy())
        spec.clear()
        return replies[len(calls)-1]
    if replies[-1] is True:
        assert len(c.load('bls',check)(c.LAST))==83
    else:
        with pytest.raises(ValueError,match='START|changed'):
            c.load('bls',check)
    assert len(calls)==len(replies)
    assert all(x==c.spec('bls') for x in calls)
    path.write_bytes(raw+b'!')
    with pytest.raises(ValueError,match='hash'):
        c.load('bls',lambda _:True)
