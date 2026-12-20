import pytest
from ruonia_shape import request,shape,NS,ACTION,SOAP


def build(when='2019-01-11',field='DateUpdate',updated='2019-01-14',repeat=''):
    header=f'<Envelope xmlns="{SOAP}"><Body><RuoniaXMLResponse xmlns="{NS}"><RuoniaXMLResult>'
    row=f'<D0>{when}T00:00:00</D0><ruo>1</ruo><vol>2</vol>{repeat}'
    if updated:
        row+=f'<{field}>{updated}T15:00:00+03:00</{field}>'
    return (header+'<Ruonia xmlns=""><ro>'+row+'</ro></Ruonia></RuoniaXMLResult></RuoniaXMLResponse></Body></Envelope>').encode()


def test_shape():
    assert request().get_header('Soapaction')=='"'+NS+ACTION+'"'
    assert b'<fromDate>2019-01-01T' in request().data and b'<ToDate>2019-01-31T' in request().data
    assert shape(build())['counts']==dict(D0=1,DateUpdate=1,ruo=1,vol=1)
    assert 'DateUpdate' not in shape(build(updated=None))['counts']


@pytest.mark.parametrize('bad',[dict(when='2018-12-31'),dict(updated='2019-01-08'),
                    dict(field='time'),dict(updated='2022-01-01'),dict(repeat='<vol>3</vol>')])
def test_bad(bad):
    with pytest.raises(ValueError):
        shape(build(**bad))
