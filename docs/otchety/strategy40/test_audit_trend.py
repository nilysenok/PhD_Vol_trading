import numpy as np
import pandas as pd
import pytest

from audit_trend import deflate, portfolio, similarity


def test_clock_corrections_do_not_renumber_rounds():
    from audit_trend import sequence, run
    seq=list(sequence(150,3))
    assert seq[:80]==list(sequence(149,0))
    assert seq[-5:]==[(149,False),(1,True),(2,True),(3,True),(150,False)]
    for stop,batches in ((149,-1),(149,4),(148,1),(150,2)):
        with pytest.raises(ValueError,match='correction scope'):
            run(stop,'unused',batches)


def test_payout_batches_preserve_clock_history_and_two_member_final_batch():
    from audit_trend import sequence, PAYOUT, saved
    seq=list(sequence(173,3,4))
    assert seq[:-5]==list(sequence(172,3))
    assert seq[-5:]==[(1,'Y'),(2,'Y'),(3,'Y'),(4,'Y'),(173,False)]
    assert PAYOUT[4]==('138A','139A')
    assert sum(len(PAYOUT[n]) if kind=='Y' else 3 for n,kind in seq)==332
    with pytest.raises(ValueError,match='unknown payout correction'):
        saved(0,'Y')


@pytest.mark.parametrize('stop, count',[(171,1),(172,-1),(172,5),(173,0),(173,3)])
def test_invalid_payout_scope_stops_before_audit(stop,count):
    from audit_trend import run
    with pytest.raises(ValueError,match='payout scope'):
        run(stop,'unused',3,count)


def test_exclude_pairs_at_unchanged_weight():
    from audit_pairs148 import pairs
    # Total 8. Any one removal passes, exactly one pair fails.
    result=pairs(dict(a=6,b=4,c=-1,d=-1))
    assert result==dict(count=6,nonpositive=1,worst=['a','b'],remaining=-2,single=2,total=8)
    assert pairs(dict(a=2,b=1,c=0))['nonpositive']==1


def test_timing_charge_requires_identical_exit():
    from audit_wait185 import shared_effect
    evening=dict(o=110,q=200,sell=278,x=111)
    morning=dict(o=100,q=100,sell=224,x=111)
    assert shared_effect(evening,morning,0)==100050
    for altered in (dict(x=112),dict(sell=225)):
        with pytest.raises(ValueError,match='different liquidation'):
            shared_effect(evening,dict(morning,**altered),0)


def test_series_boundary():
    from audit_trend import source_folder, S3
    from audit_development import run
    assert source_folder(70)==source_folder(109)==S3
    assert source_folder(110)==source_folder(149)==S3/'series02'
    for outside in (69,70+40*(len(list(S3.glob('series[0-9]*/PLAN.csv')))+1)):
        with pytest.raises(ValueError):
            source_folder(outside)
    for s2,s3 in [(39,40),(40,39)]:
        with pytest.raises(ValueError,match='scope'):
            run(s2,s3,'development_99.jsonl',1,1)


def test_independent_series_counts():
    from audit_development import schedule
    assert schedule([40,40,40,13,40,0,1])[-2:]==[('S2',40,3),('S2',1,4)]
    assert schedule([40,40,40,40,40,1,2])[-2:]==[('S3',1,3),('S2',2,4)]
    for args in ([40,40,39,40,1],[40,40,40,40,0,4,1],[40,40,41],[40,40,40,40,40,1,3,1]):
        with pytest.raises(ValueError):
            schedule(args)


def test_carry_and_excess():
    dates = pd.to_datetime(['2021-12-24','2021-12-27','2021-12-28'])
    sr, ex = portfolio(np.array([.01, .02, -.04]), np.array([.5, 1., 0.]),
                       dates, pd.Series(.0365, index=dates))
    np.testing.assert_allclose(ex, [.00995,.0197,-.04])
    assert sr == pytest.approx(ex.mean()*np.sqrt(252)/np.std([.01005,.02,-.0399],ddof=1))
    with pytest.raises(ValueError):
        portfolio(ex, np.array([1.,1.1,0.]), dates, pd.Series(.01,index=dates))


def test_nearest_tie_is_checked_against_the_stored_arithmetic():
    from audit_trend import nearest
    valid = np.ones(4,bool)
    series = np.array([-.07,.03,.01,.02])
    universe = {k:(valid,valid,series.copy()) for k in ('A','B','C')}
    rho = pd.Series(series).corr(pd.Series(series))
    pairs = [('B',1.,rho),('C',1.,np.nextafter(rho,2.))]
    events = []
    def emit(event,**fields):
        events.append((event,fields))
    assert nearest('A',universe,pairs,list(pairs[0]),emit)==pairs[0]
    assert events[0][0]=='NEAREST' and events[0][1]['compared']==2
    for bad in ([('B',1.,rho-1e-13),pairs[1]],[('B',1.,.98),pairs[1]]):
        with pytest.raises(ValueError):
            nearest('A',universe,bad,list(pairs[0]),emit)
    with pytest.raises(ValueError):
        nearest('A',universe,pairs,['B',1.,rho-1e-15],emit)


def test_similarity_missing_dates():
    mask = np.array([True,False,True,True])
    one = np.ones(4, bool)
    base = dict(a=(one, one, np.array([.3,1e4,.2,.1])),
                b=(mask, one[mask], np.array([3,2,1])),
                c=(one, ~one, np.zeros(4)))
    ab, ac = similarity('a', base)
    assert ab[0] == 'b' and ab[1:] == pytest.approx((1.,1.))
    assert ac == ('c',0.,-1.)


def test_trials_change_benchmark():
    series = np.array([.1,-.1,-.1,.1])
    first, last = (deflate(.5,series,[.1,.2,.3],n) for n in (3,300))
    assert first['var'] == pytest.approx(.01)
    assert first['skew'] == 0. and last['kurt'] == 1.
    assert first['sr0'] < last['sr0'] and first['dsr'] > last['dsr']


def test_cash_uses_observed_days_and_rounded_per_security_figures():
    from audit_trend import cash_metrics
    pos = np.zeros((31,17))
    pnl = np.zeros_like(pos)
    seen = np.zeros_like(pos,dtype=bool)
    seen[1:,:2] = True
    seen[2:,2] = True
    pos[1:4,0] = 17/3
    pnl[1:4,0] = [.01,-.02,.03]
    pnl[-1,2] = .5
    # Second eligible name is inactive. Third misses the minimum by a day.
    result = cash_metrics(pos,pnl,seen,2)
    assert result==pytest.approx(dict(ret=.5,dd=-.175,wr=33.35,expo=28.35,dd_port=-.12))
    with pytest.raises(ValueError):
        cash_metrics(pos,pnl,seen&False,2)
