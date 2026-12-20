import numpy as np
import pytest

from audit_reversal import rollup, calendar_breakdown, ledger


def test_current_and_carried_intersections_count_zero_cash_days():
    rows = np.array([(1,2,1,100,54,30),(3,3,1,0,1,0)],
                    dtype=[('day','i4'),('j','i4'),('q','i4'),('net','i8'),
                           ('sell','i2'),('next_net','i8')])
    ref = np.array([3.,0.,0.,-5.,0.])
    use = np.array([0.,0.,.1,.3,0.])
    assert calendar_breakdown(rows,ref,use)==dict(
        dates=2,net=.30,bi=-5.,additional=1,outside=.70,bi_only=3.,empty=1)


def test_reversal_rollup():
    days = np.arange('2018-12-30','2019-01-03',dtype='datetime64[D]')
    entries = np.array([(0,2,1,-1_000_000), (2,4,2,1_100_000), (3,2,1,1_100_000)],
                       dtype=[('day','i4'),('j','i4'),('q','i4'),('net','i8')])
    result = rollup(entries, days)
    assert result['first'] == -1_000_000 and result['second'] == 2_200_000
    assert result['cents'] == 1_200_000 and result['no_top3'] == -1_000_000
    assert result['drawdown_pct'] == 0 and result['dd_start_pct'] == .1
    assert result['positive_pct'] == pytest.approx(150/17)
    with pytest.raises(ValueError):
        rollup(entries[[0,0]],days)
    entries['q'][0] = 0
    with pytest.raises(ValueError):
        rollup(entries,days)


def test_overnight_crosses_sample_boundary():
    days = np.arange('2018-12-30','2019-01-03',dtype='datetime64[D]')
    rows = np.array([(1,2,1,-1_000_000,62,-2_000_000), (2,1,7,0,62,0)],
                    dtype=[('day','i4'),('j','i4'),('q','i4'),('net','i8'),
                           ('sell','i2'),('next_net','i8')])
    out = rollup(rows,days)
    assert (out['first'],out['second'],out['cents']) == (1_000_000,-2_000_000,-1_000_000)
    assert out['carry'] == 2 and out['positive_pct'] == pytest.approx(50/17)
    assert out['drawdown_pct'] == out['portfolio_dd_pct'] == .2
    with pytest.raises(ValueError,match='interval'):
        rollup(rows,days[:-1])
    rows['j'][1] = 2
    with pytest.raises(ValueError,match='interval'):
        rollup(rows,days)
    rows['sell'][0] = 51
    with pytest.raises(ValueError,match='unmatched'):
        rollup(rows,days)


def reentry_rows():
    return np.array([(0,2,1,46,55,125,35), (1,2,1,2,8,-35,0)],
                    dtype=[(k,'i8') for k in 'day j q buy sell net next_net'.split()])


def test_sale_and_reentry_on_same_date_with_offsetting_cash():
    rows = reentry_rows()
    days = np.arange('2018-12-31','2019-01-03',dtype='datetime64[D]')
    for book in (rows,rows[::-1]):
        net,active = ledger(book,len(days))
        assert net[:,2].tolist()==[90,0,0]
        assert active[:,2].tolist()==[True,True,False]
        r = rollup(book,days)
        assert (r['carry'],r['reopened'],r['first'],r['second'])==(1,1,90,0)
        assert r['positive_pct']==pytest.approx(50/17)
        split = calendar_breakdown(book,np.array([0.,-1.,0.]),np.zeros(3))
        assert split==dict(dates=1,net=0.,bi=-1.,additional=1,outside=.9,bi_only=0.,empty=1)


def test_repeated_overnight_legs_keep_both_contributions():
    rows = reentry_rows()
    rows[1]['sell'] = 56
    rows[1]['next_net'] = 60
    cash,active = ledger(rows,3)
    assert cash[:,2].tolist()==[90,-60,60]
    assert active.sum()==3 and cash.sum()==90


@pytest.mark.parametrize('buy,sell', [(0,8),(1,8),(2,2),(2,1),(54,62)])
def test_reentry_must_follow_prior_fill_and_precede_own_exit(buy,sell):
    rows = reentry_rows()
    rows[1]['buy'],rows[1]['sell'] = buy,sell
    with pytest.raises(ValueError,match='overlapping'):
        ledger(rows,3)


def multiday():
    rows = np.zeros(3,dtype=[(k,'i8') for k in 'day j q buy sell net next_net'.split()]
                    +[('future_net','i8',(10,))])
    rows['day'] = [0,2,11]
    rows['j'] = 1
    rows['q'] = [1,0,1]
    rows['buy'] = 2
    rows['sell'] = [540,-1,3]
    rows['net'] = [12,0,-2]
    rows['next_net'][0] = 7
    rows['future_net'][0,[0,2,9]] = [20,-15,2]
    return rows


def test_ten_sessions_and_inactive_rows():
    days = np.arange('2018-12-29','2019-01-10',dtype='datetime64[D]')
    for rows in (multiday(),multiday()[::-1]):
        net,active = ledger(rows,12)
        assert net[:,1].tolist()==[5,20,0,-15,0,0,0,0,0,0,2,-2]
        assert active[:,1].all() and active.sum()==12
        result = rollup(rows,days)
        assert (result['first'],result['second'],result['cents'])==(25,-15,10)
        assert (result['carry'],result['nights'],result['reopened'])==(1,10,0)
        assert result['positive_pct']==pytest.approx(25/17)


@pytest.mark.parametrize('bad', ['tail','total','overlap','sale','horizon','missing','idle','slot'])
def test_multiday_bad_cash_or_interval(bad):
    rows = multiday()
    if bad=='tail':
        rows['sell'][0] = 539
    elif bad=='total':
        rows['next_net'][0] -= 1
    elif bad in ('overlap','sale'):
        rows['day'][2] = 7 if bad=='overlap' else 10
    elif bad=='horizon':
        rows['sell'][0] = 594
    elif bad=='missing':
        rows = rows[[s for s in rows.dtype.names if s!='next_net']]
    elif bad=='idle':
        rows['future_net'][1,0] = rows['next_net'][1] = 2
    else:
        rows['buy'][0] = 54
    with pytest.raises(ValueError,match='holding'):
        ledger(rows,12)


def same_day_record():
    extra=[(k,'i8') for k in ('due','side','debit','credit','fee','next_bars')]
    extra+=[(k,'f8') for k in ('mark','o','x')]
    extra+=[('marks','f8',(10,)),('future_bars','i2',(10,))]
    r=np.zeros(1,dtype=multiday().dtype.descr+extra)
    r['q']=100
    r['side']=1
    r['buy'],r['due'],r['sell']=46,51,52
    r['o'],r['x']=100.,101.
    r['debit'],r['credit'],r['fee']=1000000,1010000,1005
    r['net']=8995
    return r


def test_same_day_marks():
    from audit_marks179 import reconstruct
    net,active,buys=reconstruct(same_day_record(),0,np.arange(2))
    assert net.sum(axis=1).tolist()==[8995,0]
    assert active.sum(axis=1).tolist()==[1,0] and len(buys)==1


@pytest.mark.parametrize('bad',['mark','marks','next_net','future_net','next_bars','future_bars'])
def test_same_day_with_carried_data(bad):
    row=same_day_record()
    row[bad]=1
    with pytest.raises(ValueError,match='same-day fields'):
        ledger(row,2)


@pytest.mark.parametrize('due,sale',[(46,50),(51,50),(51,53)])
def test_same_day_deadline(due,sale):
    row=same_day_record()
    row['due'],row['sell']=due,sale
    with pytest.raises(ValueError,match='deadline'):
        ledger(row,2)
