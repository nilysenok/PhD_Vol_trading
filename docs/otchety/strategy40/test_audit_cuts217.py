import numpy as np
import pytest

from audit_cuts217 import CASES, cohorts, stress


def test_complete_series_count_and_boundaries():
    from audit_cuts217 import scope
    assert scope(217)==(178,480)
    assert scope(257)==(218,600)
    for stop in (177,218,256,258):
        with pytest.raises(ValueError,match='complete'):
            scope(stop)


def test_overlap_uses_filled_slots_instead_of_position_size():
    from audit_cuts217 import purchases, overlap
    book=np.array([(8,1,1,10),(9,2,2,15),(9,1,1,0)],
                  dtype=[(n,'i4') for n in ('day','j','buy','q')])
    groups={'a':purchases(book)}
    book['q']*=2
    groups['b']=purchases(book[::-1])
    book['buy'][0]+=1
    groups['c']=purchases(book)
    assert overlap('abc',groups)==dict(total=6,distinct=3,shared=1,
        groups=[dict(keys=['a','b'],orders=2),dict(keys=['c'],orders=2)])
    assert overlap([],groups)==dict(total=0,distinct=0,shared=0,groups=[])
    with pytest.raises(ValueError,match='duplicate'):
        purchases(np.repeat(book,2))


def test_remove_three_settlement_dates_before_leader_and_ignore_zero_days():
    dates = np.arange('2018-12-27','2019-01-05',dtype='datetime64[D]')
    booked = np.array([[10,0],[0,9],[8,0],[0,4],[-1,0],[0,6],[1,-1],[0,0],[0,8]],dtype='i8')
    result = stress(booked,dates)
    assert result['days']==['2018-12-27','2018-12-28','2018-12-29']
    assert result['leader']==1 and result['both']==[3,14] and result['stock']==[-1,1]


def test_identical_cash_and_activity_can_have_different_controls():
    positive = dict(raw=[1,1],both=[1,2],stock=[2,2])
    zero = dict(raw=[1,0],both=[1,0],stock=[1,0])
    def series(delta):
        return {k:dict(signature='same',own=positive,delta=delta) for k in CASES}
    checks = list(cohorts({'A':series(positive),'B':series(zero)}))
    assert len(checks)==9
    for r in checks:
        assert r['passed']==['A','B'] and r['different']==1 and r['also_vs_control']==['A']
