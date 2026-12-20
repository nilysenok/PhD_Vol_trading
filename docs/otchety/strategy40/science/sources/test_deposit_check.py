from datetime import date
import pytest
import deposit_check as d


@pytest.mark.parametrize('x,y,z,answer',[(7,6,6,'short_minimum'),(7,7,9,'full_minimum'),
 (7,6,7,'short_other'),(7,9,10,'excess'),(0,0,9,'unknown')])
def test_matching(x,y,z,answer):
    v=dict(PredlVolume=x,PrivlVolume=y,MaxVolume=z)
    assert d.classify(v)==answer and d.classify(dict(v,Comment='?'))=='comment'


def test_mixed_units():
    records={}
    for line in d.PRINTS.splitlines():
        day,*values=line.split()
        records[date.fromisoformat(day)]={k:d.D(v)*(10**3 if k in d.COLUMNS[2:4] else 1)
                                          for k,v in zip(d.COLUMNS,values)}
    assert len(records)==12
    assert d.compare(records)['PrivlVolume']['accepted']==[1000]
    records[min(records)]['PrivlVolume']+=6
    assert not d.compare(records)['PrivlVolume']['accepted']


def test_boundary():
    x=b'<root><Idp><DateENT>2019-01-01T00:00:00</DateENT></Idp></root>'
    t=date(2019,1,1)
    assert d.extract(x,t,t)[0][0]==t
    with pytest.raises(ValueError):
        d.extract(x,t,date(2018,12,31))
