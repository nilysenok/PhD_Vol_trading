from datetime import date
import pytest
import miacr_check as c
from fractions import Fraction as Q


def value(x):
    return (5,6,Q(x)/100 if x is not None else None,1,1,None if x is None else 1)


def sample():
    return {date(2019,1,d):value(p) for d,p in
            [(1,701),(2,703),(3,None),(4,705),(5,716),(10,719)]}


def test_numerics():
    rows=sample()
    c0=c.coverage(rows)
    assert c0['pair']==5 and c0['changes']==2 and c0['robust']==1
    assert c0['mismatch']==[0,0,0]
    assert c.pairs(rows)==dict(equal=10,distinct=8,days=5,first=['2019-01-01','2019-01-04','4'])


def test_overlaps():
    v=sample()
    a,b,d,e,f,g=v
    s=c.measure(v,{a:(1,True),b:(1,True),e:(2,True),f:(2,False)})
    assert s['expanded']==dict(equal=2,distinct=1,days=2,first=[str(e),str(f),'11'])
    assert (s['max_run'],s['changes'],s['changes_vol'])==(1,2,1)
    assert c.measure({d:value(None)},{})['group']['first'] is None


def xml(data):
    return ('<mkr_base>'+data+'</mkr_base>').encode()


def row(k=3,d='2019-01-09',x='<d1>7.58</d1>'):
    return f'<MKR><CDate>{d}T00:00:00</CDate><p1>{k}</p1>{x}</MKR>'


def test_xml():
    values=c.rates(c.table(xml(row()+row(k=4,x='<d7>1</d7>')),c.FIRST,c.END))
    assert list(values.values())==[(Q(758,100),None,None,None,None,None)]


@pytest.mark.parametrize('bad',[row()+row(),row(k=0),row(k=7.1),row(d='2021-12-25'),
                row(x='<d1>8</d1><d1>1</d1>'),row(x='<new>0</new>'),row(x='<d1>NaN</d1>')])
def test_bad_row(bad):
    with pytest.raises(ValueError):
        c.table(xml(bad),c.FIRST,c.END)


def test_blank_is_not_zero():
    rows={date.fromisoformat(d):tuple(Q(x,100) if x is not None else None for x in t)
          for d,t in c.PRINTED.items()}
    assert c.check_print(rows)==9
    rows[date(2018,12,29)]=(Q(773,100),Q(773,100),0)
    with pytest.raises(ValueError):
        c.check_print(rows)
