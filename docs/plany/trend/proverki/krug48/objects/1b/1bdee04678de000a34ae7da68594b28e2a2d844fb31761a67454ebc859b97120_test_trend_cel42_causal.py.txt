"""Whole original phases, closed weeks, source-cache and full causal prefix."""

def test_full_positions_prefix_survives_intraday_later_h1_and_future_references():
    import cel_sel25 as A25
    import cel_grid42 as G
    import cel_metr as M
    days=pd.bdate_range('2020-01-02',periods=210);rng=np.random.default_rng(140)
    frames=[]
    for j,t in enumerate(D.TICKERS):
        c=100*np.exp(np.cumsum(.0025+.01*rng.normal(size=len(days))))
        for hr in range(9):
            value=c*(1+.00001*hr)
            frames.append(pd.DataFrame(dict(ticker=t,datetime=days+pd.Timedelta(hours=10+hr),
                            open=value,high=value*1.001,low=value*.999,close=value,volume=1.)))
    h=pd.concat(frames,ignore_index=True).sort_values(['ticker','datetime']).reset_index(drop=True)
    mk=from_hourly(h);boundary=days[190]+pd.Timedelta(hours=13)
    badh=h.copy();future=badh.datetime>boundary
    badh.loc[future,['open','high','low','close']]*=1.3
    bad=from_hourly(badh)
    # Provenance uses real altered frames, never an invented timestamp flag.
    bad.rate.loc[bad.rate.index>boundary.normalize()]=.9
    idxdates,idxclose=bad.ref['idx'];idxclose[idxdates>np.datetime64(boundary.date())]*=3
    for db in bad.bars['D'].values():db.fmkt[db.days>np.datetime64(boundary.date())]=-1
    active=False
    for p in (G.make42('G42A',2,50),G.make42('G42B',20,2),G.make42('G42C',5,1)):
        a,b=A25.positions25(mk,p,{}),A25.positions25(bad,p,{})
        for positions in (a,b):
            assert (np.abs(np.array([positions[t] for t in D.TICKERS])).sum(axis=0)/17).max()<=1+1e-9
        for t in D.TICKERS:
            clock=mk.ref['time40'][t]
            keep=clock['signal_last_ts']<=np.datetime64(boundary)
            assert np.array_equal(a[t][keep],b[t][keep])
            active |= bool(np.any(a[t][keep]))
            old=M.bar_series(mk.bars['H4'][t],a[t]);new=M.bar_series(bad.bars['H4'][t],b[t])
            prior=mk.bars['H4'][t].days<np.datetime64(boundary.date())
            for k in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(old[k][prior],new[k][prior])
    assert active
import copy
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
import cel_sel42 as S
import cel_grid42 as G
import cel_dannye as D
from test_trend_cel import caught
from test_trend_cel40_time import from_hourly,hourly40


def unit_market(direction=1):
    n=140;days=np.datetime64('2020-01-01')+np.arange(n)
    c=100+direction*np.arange(n)*.1;o=c.copy()
    daily=SimpleNamespace(days=days,o=o,h=c+2,l=c-2,c=c)
    close=np.repeat(c,2);bo=close.copy();close[41]=close[40]*.98
    bars=SimpleNamespace(day=np.repeat(days,2),days=days,didx=np.repeat(np.arange(n),2),
                         o=bo,c=close,h=np.maximum(bo,close)+2,l=np.minimum(bo,close)-2)
    daily.c[20]=close[41];daily.l[20]=min(daily.l[20],close[41]-2)
    return SimpleNamespace(bars={'D':{'AFLT':daily},'H4':{'AFLT':bars}})


def test_each_idea_changes_nonzero_days_and_preserves_every_original_multiplier():
    mk=unit_market();b=np.zeros(280,bool);b[40:80]=True;b[100:]=np.tile([0,1],90)
    m=np.full(280,.5)
    for p in (G.make42('G42A',2,50),G.make42('G42B',20,2),G.make42('G42C',5,1)):
        q,m2=S.filter_states(mk,p,{'AFLT':(b,m)},{})['AFLT']
        assert 0<q.sum()<b.sum() and np.array_equal(m2,m)


def check_weekly_cache():
    markets=[unit_market(-1),unit_market(1)];cache={};different=False
    for p in [G.make42('G42A',w,q) for w in (2,4) for q in (50,75)]:
        for mk in markets+markets[::-1]:
            d=mk.bars['D']['AFLT'];expected=S.weekly_ohlc(d.days,d.o,d.h,d.l,d.c)
            got=S.weekly_for_market(mk,'AFLT',cache)
            for k in expected:
                assert np.array_equal(got[k],expected[k],equal_nan=True)
        a,b=[S.weekly_admission(S.weekly_for_market(m,'AFLT',cache),'2020-04-20',p.q42_x,p.q42_y)[0] for m in markets]
        different|=a!=b
    assert different


def test_weekly_cache_keys_actual_market_not_ticker_shared_mutation(monkeypatch):
    check_weekly_cache();saved={}
    def wrong(mk,t,cache=None):
        if t not in saved:
            d=mk.bars['D'][t];saved[t]=S.weekly_ohlc(d.days,d.o,d.h,d.l,d.c)
        return saved[t]
    monkeypatch.setattr(S,'weekly_for_market',wrong);assert caught(check_weekly_cache)


def test_rejected_weekly_phase_cannot_recover_on_next_monday_or_place_return():
    mk=unit_market();days=mk.bars['D']['AFLT'].days
    # First phase begins without history and persists across later eligible weeks.
    b=np.zeros(280,bool);b[1:120]=True;b[130:140]=True;m=np.full(280,.5)
    p=G.make42('G42A',2,50);q,m2,_=S.phase_result(mk,p,'AFLT',b,m,{})
    assert not q[1:120].any() and q[130:140].all() and np.array_equal(m,m2)


def test_retest_preserves_real_overnight_dividend_commission_without_early_profit():
    import cel_metr as M
    h,days=hourly40(40);start=30*3
    phase_level=float(h[h.datetime==days[30]+pd.Timedelta(hours=13)].close.iloc[0])
    hit=h.datetime==days[30]+pd.Timedelta(hours=17)
    h.loc[hit,'close']=phase_level*.98;h.loc[hit,'low']=phase_level*.98-1
    later=h.datetime>=days[32]
    h.loc[later,['open','high','low','close']]+=50
    mk=from_hourly(h);bars=mk.bars['H4']['AFLT'];base=np.zeros(len(bars.c),bool);base[start:36*3]=True
    q,m=S.filter_states(mk,G.make42('G42C',5,1),{'AFLT':(base,np.full(len(base),.5))},{})['AFLT']
    want=np.zeros(len(base),bool);want[start+2:36*3]=True
    assert np.array_equal(q,want) and np.all(m==.5)
    bars.div=np.zeros(len(base));bars.div[32*3]=5
    got=M.bar_series(bars,q*m);expected=M.bar_series(bars,want*.5)
    for k in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(got[k],expected[k])
    assert got['g_close'][30]==0 and got['g_close'][32]>0 and got['g_next'][32]>0 and got['cost'].sum()>0
