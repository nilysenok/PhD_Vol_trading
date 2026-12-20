"""Use artificial counts, with exactly twenty sessions and five names per cell."""
import pytest

from audit_s601_support import ARMS, GROUPS, PAIRINGS, PERIODS, verify_support


def fixture():
    rows = []
    for a,b in PAIRINGS:
        mandatory = {'REF':['filled_both','filled_changed'],
                     'UB':['left','right','bought_left','bought_right']}.get(b,['both','right'])
        for s in PERIODS:
            for g in GROUPS:
                n = 40 if g=='filled_changed' else 20
                rows.append(dict(center=a,control=b,part=s,group=g,mandatory=str(g in mandatory),
                                 keys=n,dates=20,tickers=5,status='PASS'))
    execution = [dict(path=p,part=s,n=60,allowed=40,filled=40,state='READY')
                 for p in ARMS[1:] for s in PERIODS]
    match = dict(report=dict(trades={p:80 for p in ARMS[1:]},opportunities=120),
                 decision={k:dict(insufficient=[]) for k in 'ABC'})
    return dict(execution=execution,support=rows),match


def test_required_coverage():
    data,match = fixture()
    result = verify_support(data,match)
    assert result['A']==dict(total=80,inside=80,missed=0)
    x, = [r for r in data['support'] if r['control']=='UB' and r['part']=='R2'
          and r['group']=='bought_left']
    x.update(dates=19,status='INSUFFICIENT')
    with pytest.raises(ValueError,match='coverage decision'):
        verify_support(data,match)
    match['decision']['B']['insufficient']=['UB/R2/bought_left']
    assert verify_support(data,match)['B']['missed']==1


def test_fallback_is_not_filter_coverage():
    data,match = fixture()
    data['execution'][0]['state']='OUTSIDE_ANCHOR'
    with pytest.raises(ValueError,match='inside anchor'):
        verify_support(data,match)
