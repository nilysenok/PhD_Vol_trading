from datetime import date
from fractions import Fraction
import pytest
import treasury_check as t
import treasury_range as first


def batch():
    return dict(primary_dealer_accepted='30.00',direct_bidder_accepted='21.0',
                indirect_bidder_accepted='49',comp_accepted='100',offering_amt='101',bid_to_cover_ratio='1')


def test_share():
    assert t.numeric(batch())[0]==(Fraction(3,10),Fraction(21,100),Fraction(49,100))


@pytest.mark.parametrize('bad',['-1','29.99','0','nan','31'])
def test_stop(bad):
    with pytest.raises(ValueError):
        t.numeric(dict(batch(),primary_dealer_accepted=bad))


def test_link():
    for _,a,b in first.parts():
        url=first.query(a,b)
        t.verify_link(url,a,b)
        with pytest.raises(ValueError):
            t.verify_link(url.replace('https','http'),a,b)
        with pytest.raises(ValueError):
            t.verify_link(url.replace('cusip','price'),a,b)


def test_lag_and_gap():
    key=2018*12+11
    series={key-1:(date(2018,11,26),[],True),key:(date(2018,12,30),[],True),
            key+1:(date(2019,1,18),[],False),key+2:(date(2019,2,4),[],True),
            key+4:(date(2019,4,10),[],True)}
    s=t.frequencies({3:series,7:series})
    assert s['3']['2']['adjacent']==[0,1]
    assert s['7']['3']['primary']==[1,3]
    assert s['common_primary']['2']==[1,3]
    assert (2019,3) in s['3']['missing']
    assert (2019,1) not in s['3']['missing']
