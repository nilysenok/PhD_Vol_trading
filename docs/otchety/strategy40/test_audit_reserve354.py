import numpy as np
import pytest

from audit_reserve354 import calendar, flags, report, PROFILES


def book(days):
    b=np.zeros(len(days),dtype=[(k,'i2') for k in
        ('day','j','sell','release','q','buy','net','debit','o','x','nday')])
    b['day']=days
    b['q']=1
    b['release']=b['day']+8
    b['sell']=224
    b['nday']=b['day']-1
    b['buy']=2
    return b


def test_calendar():
    x=book([607,611,615,616,622,629])
    b=book([616,607])
    ix,omitted=calendar(x,b,8,630)
    assert list(ix)==[3,0]
    assert omitted==[(1,1),(2,1),(4,None),(5,None)]


@pytest.mark.parametrize('bad',[[607,607],[607,615],[615],[607,616,617]])
def test_incomplete_or_duplicate(bad):
    with pytest.raises(ValueError):
        calendar(book([607,615,616]),book(bad),8,630)


@pytest.mark.parametrize('sale,q,cause',[(217,1,'sold'),(218,1,'held'),(224,1,'held'),(0,0,'empty')])
def test_clock(sale,q,cause):
    b=book([1500])
    b['sell'],b['q']=sale,q
    assert flags(book([1504]),b,[(0,0)],2)[cause].tolist()==[True]


def test_empty_needs_reservation():
    b=book([607])
    b['q']=0
    with pytest.raises(ValueError,match='reservation'):
        flags(book([616]),b,[(0,0)],2)


def test_late_sale_and_books():
    days=np.arange('2017-01-01','2022-01-01',dtype='datetime64[D]')
    x=book([607,612,1500])
    x['release']=x['day']+4
    x['net']=[100,-300,-200]
    t=x[[0,2]]
    t['release']=t['day']+8
    t['net'][0]=95
    u=t.copy()
    u['sell'][0]=440
    u['net'][0]=-120
    books={'T':t,'U':u,'V':t,'X':x}
    rows={'extra':{}}
    for k in 'TUV':
        claims={tag:[[0,0],[0,0]] for tag in ('held','closed','empty','edge')}
        claims['held' if k=='U' else 'closed'][0]=[1,-3]
        rows['extra'][k]=dict(omitted_at_order=claims,missed=[[1,-3],[0,0]])
    result=report(rows,books,days,PROFILES[355],0)
    assert result['size']==[-5,0]
    assert result['cases']['U']['net_vs_x']==[80,0]
    assert result['cases']['V']['net_vs_x']==[295,0]
    rows['extra']['V']['omitted_at_order']['closed'][0][1]=3
    with pytest.raises(ValueError,match='category split'):
        report(rows,books,days,PROFILES[355],0)
