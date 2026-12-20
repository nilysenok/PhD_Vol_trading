from datetime import date
import pytest
import miacr as m


def doc(*rows):
    body=''.join(f'<MKR><CDate>{d}T00:00:00+03:00</CDate><p1>{k}</p1>{f}</MKR>' for d,k,f in rows)
    return (f'<Envelope xmlns="{m.SOAP}"><Body><MKRXMLResponse xmlns="{m.NS}"><MKRXMLResult>'
            f'<mkr_base xmlns="">{body}</mkr_base></MKRXMLResult></MKRXMLResponse></Body></Envelope>').encode()


def test_range():
    p=list(m.parts())
    assert len(p)==8 and p[0][1:]==(date(2015,1,1),date(2021,12,24))
    assert all((n[1]-o[2]).days==1 for o,n in zip(p[1:],p[2:]))
    for _,a,b in p:
        req=m.request(a,b)
        assert req.get_header('Soapaction')=='"http://web.cbr.ru/MKRXML"'
        assert f'<fromDate>{a}T'.encode() in req.data and f'<ToDate>{b}T'.encode() in req.data


@pytest.mark.parametrize('a,b',[(m.END,m.START),(date(2014,12,31),m.END),(m.START,date(2021,12,25))])
def test_bad_request(a,b):
    with pytest.raises(ValueError):
        m.request(a,b)


@pytest.mark.parametrize('k,f',[(17,''),(3.1,''),(4,'<d1>0</d1><d1>1</d1>'),(7,'<d10>0</d10>'),
                                  (3,'<d1>NaN</d1>'),(3,'<d1>2e9</d1>')])
def test_fields(k,f):
    with pytest.raises(ValueError):
        m.parse(doc((m.START,k,f)),m.START,m.END)


def test_keys():
    row=(m.END,3,'<d1>1</d1>')
    for x in (doc(),doc(row,row),doc(('2021-12-25',7,'')),b'<!ENTITY'+doc(row)):
        with pytest.raises(ValueError):
            m.parse(x,m.START,m.END)


def test_coverage():
    rows=[]
    for d,val in [(1,'10.0'),(2,'10.02'),(3,'10.05'),(4,None),(5,'10.09'),(10,'9')]:
        rows.extend([(date(2019,1,d),k,f'<d1>{p}</d1>') for k,p in ((3,5),(4,7),(7,val)) if p])
    rows.append((date(2019,1,4),7,'<d7>11</d7>'))
    data=m.parse(doc(*rows),m.START,m.END)
    assert m.coverage(data,m.START,m.END)==dict(days=6,d1=[6,6,5,0,0,0],pair=5,triple=5,
        months=1,changes=2,changed_months=1,robust=1,mismatch=[6,6,5])
