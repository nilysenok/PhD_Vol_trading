import pytest
import deposit_shape as d


def example(stamp='2019-01-15',extra=''):
    return (f'<soap:Envelope xmlns:soap="{d.SOAP}"><soap:Body>'
       f'<ItogiDepoAuctXMLResponse xmlns="{d.NS}"><ItogiDepoAuctXMLResult>'
       '<ItogiDepoAuct xmlns=""><Idp>'
       f'<DateENT>{stamp}T00:00:00+03:00</DateENT><KOTotal>7</KOTotal>{extra}'
       '</Idp></ItogiDepoAuct></ItogiDepoAuctXMLResult></ItogiDepoAuctXMLResponse>'
       '</soap:Body></soap:Envelope>').encode()


def test_contract():
    r=d.request()
    assert r.full_url==d.SERVICE and r.get_method()=='POST'
    assert b'<OnDate>2019-01-01T' in r.data and b'<ToDate>2019-01-31T' in r.data
    assert d.shape(example())['counts']==dict(DateENT=1,KOTotal=1)


@pytest.mark.parametrize('bad',[example('2018-12-31'),example('2019-02-01'),b'<!ENTITY',
                           example(extra='<New/>'),example(extra='<KOTotal/>')])
def test_bad(bad):
    with pytest.raises(ValueError):
        d.shape(bad)
