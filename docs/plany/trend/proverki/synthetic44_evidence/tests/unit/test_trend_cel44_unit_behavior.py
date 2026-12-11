"""Narrow RED existing PUBLIC methods, not a missing new unit-module test."""
import numpy as np
import pytest
from unit_fixture44 import (synthetic_market,long_IRAO_states,bar,
                           cross_held_close,D)
import cel_grid44 as G
import cel_sel44 as S
import cel_sel25 as ALLOC
import cel_metr as M


def test_rank_rejects_known_mixed_unit_levels():
    mk=synthetic_market();pt=G.make44('G44A',4,126)
    f=np.datetime64('2015-01-22','D')
    score=S.scores44(mk,pt,f)
    # Old raw jump must not become a finite high percentile rank.
    assert np.isneginf(score[D.TICKERS.index('IRAO')]), 'cross-unit levels admitted into rank'
    assert np.isfinite(np.delete(score,D.TICKERS.index('IRAO'))).all()


def test_phase_rejects_mixed_F_before_price_comparison():
    mk=synthetic_market()
    days=np.array(['2014-12-18','2015-01-20','2015-01-21'],dtype='datetime64[D]')
    mk.bars['H4']['IRAO']=bar([.0071,.79,.80],days,mk.cal['H4'])
    q,m,reasons=S.phase_result(mk,G.make44('G44B',2,50),'IRAO',
                                np.ones(3,bool),np.ones(3))
    assert list(q)==[True,False,False], 'phase compared frozen F across unit eras'
    assert np.array_equal(m,np.ones(3))


def test_positions_refuse_unpriceable_effective_cash_leg(monkeypatch):
    mk=synthetic_market();states=long_IRAO_states(mk)
    monkeypatch.setattr(ALLOC.S22,'states22',lambda mk,pt,cache=None:states)
    point=G.make44('G44B',2,50)
    _,keys,grid,held,mul=ALLOC.held_grid25(mk,point,{})
    j=D.TICKERS.index('IRAO')
    # Adequate valid pre-boundary history, real rank/WPA/abs/allocator:
    # the last own old-unit bar has an actual selected holding.
    previous_own_key=keys['IRAO'][-3]
    at=np.searchsorted(grid,previous_own_key)
    assert held[at,j] and mul[at,j]>0, 'cash regression fixture never held IRAO'
    seen=[]
    def no_money(*a,**kw):
        seen.append(True)
        raise AssertionError('cash engine reached before positions refusal')
    monkeypatch.setattr(M,'bar_series',no_money)
    with pytest.raises(ValueError) as error:
        ALLOC.positions25(mk,point,{})
    assert type(error.value).__name__=='UnitPricingError'
    assert seen==[]


def test_removed_finance_is_unknown_before_unsafe_M_call(monkeypatch):
    mk=synthetic_market();states=long_IRAO_states(mk)
    monkeypatch.setattr(S.S22,'states22',lambda mk,pt,cache=None:states)
    original=M.bar_series
    def guarded_money(b,s,*a,**kw):
        assert not cross_held_close(b,s).any(), 'unsafe removed attribution passed to M.bar_series'
        return original(b,s,*a,**kw)
    monkeypatch.setattr(M,'bar_series',guarded_money)
    result=S.diagnostics(mk,G.make44('G44C',63,50),{})
    row=result['episode_diagnostics']['IRAO']['2015']
    assert row['blocked_days']==2
    assert row['blocked_positive_pct'] is None or row.get('unknown_finance_days',0)>0
    assert 'unit' in str(row).lower(), 'no explicit unit-unknown reason'
