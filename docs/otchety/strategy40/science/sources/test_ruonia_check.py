from datetime import date
import pytest
import ruonia_check as rc

D=date.fromisoformat


def sample(d='2021-05-14',p='2021-05-17',vol='2'):
    parts=f'<D0>{d}T00:00:00+03:00</D0><ruo>1</ruo>'
    if vol:
        parts+=f'<vol>{vol}</vol>'
    if p:
        parts+=f'<DateUpdate>{p}T15:00:00.01+03:00</DateUpdate>'
    return '<ro>'+parts+'</ro>'


def parse(*s):
    return rc.records(('<Ruonia xmlns="http://test">'+''.join(s)+'</Ruonia>').encode(),rc.FIRST,rc.END)


def test_one():
    row,=parse(sample())
    assert row[:4]==(D('2021-05-14'),D('2021-05-17'),True,True)
    assert rc.stamp('2021-05-17T15:00:00.0000000+03:00',row[0])[1] is False
    assert rc.stamp('2021-05-17T15:00:00.0000001+03:00',row[0])[1] is True


@pytest.mark.parametrize('bad',[sample(p='2021-05-14'),sample(vol='NaN'),sample(vol='0'),sample()*2,
    sample().replace('15:00','25:00'),sample().replace('+03','+04'),sample().replace('vol','ruo'),
    sample(d='2021-12-25',p='2021-12-27'),sample(p='2021-12-31'),sample().replace('1</ruo>','</ruo>')])
def test_bad(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_no_bridge():
    rows=parse(sample(),sample('2021-05-17',None),sample('2021-05-18','2021-05-19'),
               sample('2021-05-19','2021-05-20',None),sample('2021-05-20','2021-05-21'))
    got=rc.check(rows)
    assert got['one']['level']=={'R2':3} and not got['one']['change']
    assert got['later_gaps']==1


def test_cutoffs():
    rows=parse(sample('2018-12-27','2018-12-30'),sample('2018-12-28','2018-12-31'),
               sample('2021-12-24','2021-12-29'))
    assert rc.count(rows,1)['level']=={'R1':1,'R2':2}
    assert rc.count(rows,2)['level']=={'R2':2}
    assert rc.count(rows,2)['change']=={'R2':1}


def test_order():
    with pytest.raises(ValueError,match='publication order'):
        rc.check(parse(sample(),sample('2021-05-15','2021-05-17')))


def test_reserve():
    r=rc.check(parse(sample(vol=None),sample('2021-05-17','2021-05-18',None),
                     sample('2021-05-18','2021-05-19',None)))
    assert r['reserve_D0'] and not r['reserve_published']
