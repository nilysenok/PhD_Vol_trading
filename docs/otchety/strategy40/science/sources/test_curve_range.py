from datetime import date,timedelta
from fractions import Fraction
import pytest
import curve_range as c


def mock():
    m=c.METHOD
    row='<D0>2015-01-02T00:00:00+03:00</D0>'+''.join(f'<{f}>{v}</{f}>' for f,v in zip(c.FIELDS,range(12)))
    return (f'<s:Envelope xmlns:s="{c.SOAP}"><s:Body><{m}Response xmlns="{c.NS}"><{m}Result>'
           f'<zcyc_params xmlns=""><ZCYC>{row}</ZCYC></zcyc_params></{m}Result></{m}Response>'
           '</s:Body></s:Envelope>').encode()


def test_shape():
    result=c.parse(mock(),c.FIRST,c.LAST)
    assert c.coverage(result)['complete']==1
    assert c.factors(next(iter(result.values())))==(0,8,4-Fraction(56,39))
    assert c.factors([1,1,1,1,8,1,1,1,40])==(1,39,0)


@pytest.mark.parametrize('bad',[b'2014-12-31',b'2021-12-25',b'2021-12-31',b'2016-02-31'])
def test_scope(bad):
    with pytest.raises(ValueError):
        c.parse(mock().replace(b'2015-01-02',bad),c.FIRST,c.LAST)


def test_ranges():
    parts=list(c.ranges())
    assert len(parts)==8 and parts[0][1:]==(parts[1][1],parts[-1][2])
    for (n,a,b),(m,d,e) in zip(parts[1:],parts[2:]):
        assert d-b==timedelta(days=1)
    for n,a,b in parts:
        req=c.request(a,b)
        assert req.full_url==c.SERVICE and str(a).encode() in req.data and str(b).encode() in req.data
    with pytest.raises(ValueError):
        c.request(c.FIRST,date(2021,12,25))


@pytest.mark.parametrize(('old','bad'),[(b'v_0_75',b'v_0_25'),(b'v_0_75',b'unknown'),
    (b'>8<',b'>NaN<'),(b'00:00:00',b'00:01:00'),(b'ZCYC',b'wrong')])
def test_bad(old,bad):
    with pytest.raises(ValueError):
        c.parse(mock().replace(old,bad),c.FIRST,c.LAST)


def test_missing():
    sample=c.parse(mock().replace(b'>8<',b'><'),c.FIRST,c.LAST)
    row=next(iter(sample.values()))
    assert c.factors(row) is None
    data={1:(1,)*12,2:row,3:(0,)*12,4:(1,)*12}
    assert c.coverage(data)['directions']=={'+00':1}
