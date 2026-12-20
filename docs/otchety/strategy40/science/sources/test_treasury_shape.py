import json
from urllib.parse import parse_qs,urlsplit
import pytest
import treasury_shape as t


def sample(scale=1):
    r=dict.fromkeys(t.KEYS,'0')
    r.update(auction_date='2021-08-26',announcemt_date='2021-08-19',cusip='91282CCV1',
             security_type='Note',security_term='7-Year')
    r.update({k:str(v/scale) for k,v in zip(t.PARTS,t.PDF)})
    return dict(data=[r],meta={'total-count':1,'total-pages':1})


@pytest.mark.parametrize('scale',[1,1000,1000000])
def test_shape(scale):
    assert t.shape(json.dumps(sample(scale)).encode())['factor']==scale


def test_link():
    q=parse_qs(urlsplit(t.url()).query)
    assert q['filter']==['auction_date:eq:2021-08-26,security_type:eq:Note']
    assert all(v not in t.url() for v in ['price','yield'])


@pytest.mark.parametrize('field,value',[('auction_date','2021-08-25'),('cusip','other'),
                                       ('announcemt_date','2021-08-26'),('comp_accepted','5'),
                                       ('security_type','Bill'),('extra','1')])
def test_corrupt(field,value):
    raw=sample()
    raw['data'][0][field]=value
    with pytest.raises(ValueError):
        t.shape(json.dumps(raw).encode())


def test_stop():
    raw=sample()
    raw['meta']['total-pages']=2
    with pytest.raises(ValueError):
        t.shape(json.dumps(raw).encode())
    with pytest.raises(ValueError):
        t.decode(b'{"data":[],"data":[]}')
