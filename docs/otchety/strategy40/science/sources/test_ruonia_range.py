from datetime import date
import pytest
import ruonia_range as r
from xml.etree import ElementTree as ET


def test_scope():
    for _,a,b in r.parts():
        b=min(b,r.CUTOFF)
        body=list(ET.fromstring(r.query(a,b).data)[0][0])
        assert [x.text[:10] for x in body]==[str(a),str(b)]
        assert [x.tag.split('}')[-1] for x in body]==['fromDate','ToDate']
    with pytest.raises(ValueError):
        r.query(r.FIRST,r.LAST)


def test_date():
    d=date(2018,1,7)
    assert r.publication('2018-01-08T00:00:00Z',d).day==8
    for bad in ('2017-12-27T00:00:00','2021-12-31T00:00:00'):
        with pytest.raises(ValueError):
            r.publication(bad,d)


def test_duplicates():
    rows=[(date(2019,1,i),dict(ruo='4',vol='1',DateUpdate=f'2019-01-{i+1:02}T00:00:00'))
          for i in range(1,18)]
    rows[0][1].pop('vol')
    rows[1][1]['vol']='0'
    rows[2][1]['DateUpdate']=rows[3][1]['DateUpdate']
    rows[4][1].pop('DateUpdate')
    data=r.coverage(rows,rows)
    assert data['usable']=={2019:12} and data['same_issue']==1 and data['zero']=={'vol':1}
    with pytest.raises(ValueError):
        r.coverage(rows,rows[:9])
