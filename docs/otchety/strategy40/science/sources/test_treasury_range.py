from datetime import date
import json
from urllib.parse import parse_qs,urlsplit
import pytest
import treasury_range as t


def sample():
    rows=[]
    for (day,code),values in t.REFERENCE.items():
        d=dict.fromkeys(t.KEYS,'No')
        d.update(auction_date=day,cusip=code,security_type='Note',bid_to_cover_ratio='1.3',
                 announcemt_date=day[:-2]+'01',security_term='3-Year' if day.startswith('2019') else '7-Year',
                 offering_amt='62000000000')
        if day=='2021-08-26':
            d.update(announcemt_date='2021-08-19')
        d.update(dict(zip(t.PARTS,map(str,values))))
        rows.append(d)
    return dict(data=rows,meta={'total-count':3,'total-pages':1})


def parse(d):
    return t.parse(json.dumps(d).encode(),t.FIRST,t.END)


def test_same():
    a=parse(sample())
    result=t.verify(a,a.copy())
    assert result['checked']==12 and result['all']['months']==3 and result['common_months']==0
    assert result['by_term']['7-Year']['changed']['direct_bidder_accepted']==1
    with pytest.raises(ValueError):
        t.verify(a,dict(list(a.items())[1:]))


def test_windows():
    whole,*years=list(t.parts())
    assert sum(1+(b-a).days for _,a,b in years)==1+(whole[2]-whole[1]).days
    for _,a,b in [whole]+years:
        q=parse_qs(urlsplit(t.query(a,b)).query)
        assert f'auction_date:gte:{a},auction_date:lte:{b}' in q['filter'][0]
        assert q['fields']==[','.join(t.KEYS)]
    with pytest.raises(ValueError):
        t.query(t.FIRST,date(2021,12,29))


@pytest.mark.parametrize('k,x',[('auction_date','2021-12-29'),('announcemt_date','2021-08-28'),
                                  ('security_type','Bond'),('security_term','10-Year'),
                                  ('comp_accepted','1.1'),('direct_bidder_accepted','NaN'),
                                  ('bid_to_cover_ratio','0'),('extra','1')])
def test_failure(k,x):
    payload=sample()
    payload['data'][-1][k]=x
    with pytest.raises(ValueError):
        parse(payload)


def test_pdf():
    p=sample()
    p['data'][0]['direct_bidder_accepted'],p['data'][0]['primary_dealer_accepted']=(
        p['data'][0]['primary_dealer_accepted'],p['data'][0]['direct_bidder_accepted'])
    a=parse(p)
    with pytest.raises(ValueError,match='PDF'):
        t.verify(a,a)


def test_duplicate():
    p=sample()
    p['data'][0]=p['data'][1]
    with pytest.raises(ValueError):
        parse(p)
