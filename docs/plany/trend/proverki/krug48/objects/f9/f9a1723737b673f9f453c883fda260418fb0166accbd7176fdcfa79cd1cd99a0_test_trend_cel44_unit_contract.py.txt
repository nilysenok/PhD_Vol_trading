"""Unit44.1 known answers, written before reading new unit source; GREEN HOLD."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from unit_fixture44 import bar,synthetic_market,D
from unit_oracle44 import pair_ok as own_pair,phase_mask,cash_legs,used_wp_pairs
import cel_unit44 as U
import cel_grid44 as G
import cel_sel44 as S


@pytest.mark.parametrize('ticker',['IRAO','SBER'])
@pytest.mark.parametrize('current',[False,True])
def test_pairwise_arithmetic_and_visibility(ticker,current):
    left=np.array(['2014-12-17','2014-12-18','2015-01-20','2015-01-21'],dtype='datetime64[D]')
    right=np.array(['2014-12-18','2015-01-20','2015-01-21','2015-01-22'],dtype='datetime64[D]')
    visible=right<=np.datetime64('2015-01-21') if current else right<np.datetime64('2015-01-21')
    expected=own_pair(ticker,left[visible],right[visible],'2015-01-21',current)
    assert np.array_equal(U.pair_ok(ticker,left[visible],right[visible],np.datetime64('2015-01-21'),current),expected)
    with pytest.raises(ValueError):
        U.pair_ok(ticker,left,right,np.datetime64('2015-01-21'),current)


def test_no_future_boundary_ban_before_first_post_quote():
    assert bool(U.pair_ok('IRAO',np.datetime64('2014-12-17'),np.datetime64('2014-12-18'),np.datetime64('2015-01-20')))
    with pytest.raises(ValueError):
        U.pair_ok('IRAO',np.datetime64('2015-01-21'),np.datetime64('2015-01-22'),np.datetime64('2015-01-20'))


@pytest.mark.parametrize('which',['left','right','decision'])
def test_missing_endpoint_or_decision_is_malformed(which):
    dates={'left':np.datetime64('2014-12-17'),'right':np.datetime64('2014-12-18'),
           'decision':np.datetime64('2015-01-20')}
    dates[which]=np.datetime64('NaT')
    with pytest.raises(ValueError):
        U.pair_ok('IRAO',dates['left'],dates['right'],dates['decision'])


def test_level_invalid_is_distinct_from_economic_false():
    mk=synthetic_market();f=np.datetime64('2015-01-22')
    mask=U.level_mask44(mk,G.make44('G44A',4,126),f)
    j=D.TICKERS.index('IRAO')
    assert not mask[j]
    # Other16 flat prices fail abs-growth economically, not data units.
    assert np.delete(mask,j).all()


def test_phase_allow_mask_true_outside_and_base_zero_stays_zero():
    days=np.array(['2014-12-17','2014-12-18','2015-01-20','2015-01-21','2015-01-22','2015-01-23'],dtype='datetime64[D]')
    base=np.array([0,1,1,1,0,1],bool)
    got=U.phase_units44(base,days,'IRAO')
    assert np.array_equal(got,phase_mask(base,days,'IRAO'))
    assert list(got)==[True,True,False,False,True,True]
    assert list(base&got)==[False,True,False,False,False,True]
    assert np.array_equal(U.phase_units44(base,days,'SBER'),np.ones(6,bool))


def test_public_phase_result_ANDs_allow_mask_with_original_base():
    mk=synthetic_market()
    days=np.array(['2014-12-16','2014-12-17','2014-12-18','2015-01-20','2015-01-20','2015-01-21'],dtype='datetime64[D]')
    hb=bar([.007,.007,.0071,.79,.78,.80],days,mk.cal['H4'])
    hb.days,hb.didx=np.unique(days,return_inverse=True)
    hb.cal=np.searchsorted(mk.cal['H4'],hb.days)
    mk.bars['H4']['IRAO']=hb
    base=np.array([0,1,1,0,1,1],bool)
    q,_,_=S.phase_result(mk,G.make44('G44A',4,126),'IRAO',base,np.ones(6))
    assert np.array_equal(q,base)
    assert not q[0] and not q[3]


def money_bar():
    days=np.array(['2014-12-17','2014-12-18','2015-01-20'],dtype='datetime64[D]')
    b=bar([.007,.0071,.79],days,days)
    b.o[-1]=.80;b.h[-1]=.81;b.l[-1]=.78
    return b


@pytest.mark.parametrize('state,leg', [([0,1,0],'close'),([1,0,0],'next_gap')])
def test_cash_guard_uses_actual_leg_lags_not_current_q(state,leg):
    b=money_bar();before=deepcopy(b);state=np.asarray(state,float)
    issues=U.cash_issues44(b,state,'IRAO')
    assert [(x['leg'],x['bar_index'],x['exposure']) for x in issues]==cash_legs(b,state)
    assert {x['leg'] for x in issues}=={leg}
    assert all(x['ticker']=='IRAO' and x['reason'] for x in issues)
    for key in ('c','o','h','l','day'):assert np.array_equal(getattr(b,key),getattr(before,key))
    with pytest.raises(U.UnitPricingError):U.assert_cash44(b,state,'IRAO')


def test_zero_gap_and_new_intraday_not_whole_day_unknown():
    b=money_bar()
    # Current entry at new close has no prior effective position at the gap.
    assert U.cash_issues44(b,np.array([0,0,1.]),'IRAO')==[]
    # Next gap held by state two bars ago, suppressed by previous xc only.
    b.xc=np.array([0,1,0.])
    assert U.cash_issues44(b,np.array([1,0,0.]),'IRAO')==[]
    # cm removes the actual previous state; current q alone cannot do this.
    b.xc=None;b.cm=np.array([1,0,1.])
    assert U.cash_issues44(b,np.array([0,1,0.]),'IRAO')==[]


def wp_market():
    mk=synthetic_market()
    pre=mk.bars['D']['IRAO'].days[:-2]
    post=pd.bdate_range('2015-01-20','2015-12-01').values.astype('datetime64[D]')
    global_days=pd.bdate_range('2014-01-01','2015-12-01').values.astype('datetime64[D]')
    own=np.r_[pre,post];values=np.r_[np.linspace(.005,.0071,len(pre)),np.linspace(.79,1.10,len(post))]
    for t in D.TICKERS:
        days,c=(own,values) if t=='IRAO' else (global_days,np.ones(len(global_days))*100)
        mk.bars['D'][t]=bar(c,days,global_days)
        mk.bars['H4'][t]=bar(c,days,global_days)
    mk.cal={'D':global_days,'H4':global_days}
    series={t:(b.days.copy(),np.r_[False,np.ones(len(b.c)-1,bool)],
               np.r_[False,b.c[1:]>b.c[:-1]]) for t,b in mk.bars['D'].items()}
    return mk,series,np.datetime64('2015-12-02','D')


def test_two_masks_do_not_corrupt_level_rank_for_bad_WPA_scalar():
    mk,series,f=wp_market();p=G.make44('G44A',4,126);j=D.TICKERS.index('IRAO')
    assert U.level_mask44(mk,p,f)[j]
    assert not U.wp_mask44(mk,p,f,series)[j]
    # All selected outcomes are dimensionless; only the bad used pair matters.
    days,selected,up=series['IRAO'];selected[days==np.datetime64('2015-01-20')]=False
    assert used_wp_pairs(days,selected,f)
    assert U.wp_mask44(mk,p,f,series)[j]


def test_masked_out_bad_pair_and_min20_undefined_do_not_become_level_invalid():
    mk,series,f=wp_market();p=G.make44('G44B',2,50);j=D.TICKERS.index('IRAO')
    days,selected,up=series['IRAO'];selected[:]=False
    assert U.level_mask44(mk,p,f)[j]
    assert U.wp_mask44(mk,p,f,series)[j]


def test_truncated_504_does_not_require_new_full_warmup():
    mk=synthetic_market();dates=pd.bdate_range('2017-01-01',periods=80).values.astype('datetime64[D]')
    for t in D.TICKERS:
        mk.bars['D'][t]=bar(np.linspace(100,120,80),dates,dates)
        mk.bars['H4'][t]=bar(np.linspace(100,120,80),dates,dates)
    mk.cal={'D':dates,'H4':dates};mk.last=pd.Timestamp(dates[-1])
    mk.rate=pd.Series(0.,index=pd.date_range('2016-12-31',mk.last))
    series={t:(dates,np.r_[False,np.ones(79,bool)],np.r_[False,np.ones(79,bool)]) for t in D.TICKERS}
    f=dates[-1]+np.timedelta64(1,'D')
    assert U.wp_mask44(mk,G.make44('G44A',4,126),f,series).all()


def test_tail_invalid_pair_is_unknown_full_window_without_trimming():
    close=np.r_[np.linspace(100,102,21),np.linspace(10200,11000,107)]
    valid=np.ones(len(close)-1,bool);valid[20]=False
    got=S.tail_concentration(close,63,return_valid=valid)
    assert np.isnan(got[:84]).all()
    assert np.array_equal(got[84:],np.zeros(len(close)-84))


def test_giveback_unit_allow_mask_precedes_F_peak_comparison():
    q,m,reasons=S.giveback_phase(np.ones(3,bool),np.ones(3),
        np.array([.0071,.79,.80]),2,50,unit_ok=np.array([1,0,0],bool))
    assert list(q)==[True,False,False] and np.array_equal(m,np.ones(3))
    assert 'unit' in str(reasons).lower()


def test_mutant_allow_mask_returned_as_filtered_state_is_caught(monkeypatch):
    original=U.phase_units44
    monkeypatch.setattr(U,'phase_units44',lambda base,days,ticker:np.asarray(base,bool)&original(base,days,ticker))
    with pytest.raises(AssertionError):
        test_phase_allow_mask_true_outside_and_base_zero_stays_zero()


def test_mutant_missing_pair_guard_is_caught(monkeypatch):
    monkeypatch.setattr(U,'pair_ok',lambda t,left,right,d,current=False:np.ones(np.broadcast_arrays(left,right)[0].shape,bool))
    with pytest.raises(AssertionError):
        test_pairwise_arithmetic_and_visibility('IRAO',False)


def test_mutant_missing_cash_guard_is_caught(monkeypatch):
    monkeypatch.setattr(U,'cash_issues44',lambda *a:[])
    with pytest.raises(AssertionError):
        test_cash_guard_uses_actual_leg_lags_not_current_q([0,1,0],'close')


@pytest.mark.parametrize('ignored',['cm','xc'])
def test_mutant_ignored_effective_mask_is_caught(monkeypatch,ignored):
    original=U.cash_issues44
    def broken(b,s,t):
        copy=deepcopy(b);setattr(copy,ignored,None)
        return original(copy,s,t)
    monkeypatch.setattr(U,'cash_issues44',broken)
    with pytest.raises(AssertionError):
        test_zero_gap_and_new_intraday_not_whole_day_unknown()


def test_mutant_new_505_warmup_is_caught(monkeypatch):
    monkeypatch.setattr(U,'wp_mask44',lambda mk,p,f,series:np.array([len(series[t][0])>=505 for t in D.TICKERS]))
    with pytest.raises(AssertionError):
        test_truncated_504_does_not_require_new_full_warmup()


def test_mutant_ignored_tail_validity_is_caught(monkeypatch):
    original=S.tail_concentration
    monkeypatch.setattr(S,'tail_concentration',lambda c,w,return_valid=None:original(c,w))
    with pytest.raises(AssertionError):
        test_tail_invalid_pair_is_unknown_full_window_without_trimming()
