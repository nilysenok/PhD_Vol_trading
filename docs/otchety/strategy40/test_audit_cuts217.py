import numpy as np

from audit_cuts217 import CASES, cohorts, stress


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
