"""Private timestamp provenance from synthetic H1, no invented exact clock."""
from dataclasses import replace
import copy
import numpy as np
import pandas as pd
import pytest
import cel_dannye as D
import cel_dannye3 as D3
import cel_dannye40 as T


def hourly40(n=160):
    days=pd.bdate_range('2020-01-02',periods=n)
    rows=[]
    for i,day in enumerate(days):
        for hr in range(9):
            c=100+.2*i+.01*hr
            rows.append(dict(ticker='AFLT',datetime=day+pd.Timedelta(hours=10+hr),
                             open=c,high=c+1,low=c-1,close=c+.1,volume=1.))
    return pd.DataFrame(rows),days


def from_hourly(h):
    days=pd.DatetimeIndex(h.datetime.dt.normalize().unique()).sort_values()
    rate=pd.Series(0.,index=pd.date_range(days[0]-pd.Timedelta(days=400),days[-1]))
    mk=D3.build_market3(h,pd.Series(np.arange(len(days))+100.,index=days),rate=rate)
    return T.attach_time40(mk,h)


def test_mapping_reproduces_legacy_ohlc_and_day_bitwise_and_explicit_membership():
    h,days=hourly40(4);mk=from_hourly(h);clock=mk.ref['time40']['AFLT']
    assert np.array_equal(clock['h1_ts'],h.datetime.values)
    expected=[]
    for d in range(4):expected.extend([np.arange(d*9,d*9+4),np.arange(d*9+4,d*9+8),np.array([d*9+8])])
    assert all(np.array_equal(a,b) for a,b in zip(clock['h4_members'],expected))
    for ix,first,last in zip(expected,clock['signal_first_ts'],clock['signal_last_ts']):
        assert first==h.datetime.values[ix[0]] and last==h.datetime.values[ix[-1]]
    assert replace(mk,bars=copy.deepcopy(mk.bars)).ref['time40'] is mk.ref['time40']
    for tf,frame in [('H1',h),('H4',D.to_h4(h))]:
        for col,attr in [('open','o'),('high','h'),('low','l'),('close','c')]:
            a,b=frame[col].to_numpy(float),getattr(mk.bars[tf]['AFLT'],attr)
            assert a.dtype==b.dtype and a.tobytes()==b.tobytes()


def test_mapping_rejects_unsorted_ambiguous_clock_and_changed_source_or_base():
    h,_=hourly40(4);mk=from_hourly(h)
    bad=[]
    d=h.copy();d.loc[1,'datetime']=d.loc[0,'datetime'];bad.append(d)
    bad.append(h.iloc[::-1].reset_index(drop=True))
    d=h.copy();d.loc[0,'datetime']=pd.NaT;bad.append(d)
    d=h.copy();d.loc[0,'open']+=.01;bad.append(d)
    bad.append(h.drop(columns='datetime'))
    d=h.copy();d['datetime']=d.datetime.dt.tz_localize('UTC');bad.append(d)
    for d in bad:
        with pytest.raises((ValueError,TypeError)):T.attach_time40(copy.deepcopy(mk),d)
    corrupted=copy.deepcopy(mk);corrupted.bars['H4']['AFLT'].c[0]+=.001
    with pytest.raises(ValueError):T.attach_time40(corrupted,h)


def test_private_loader_uses_same_bounded_h1_source_and_never_ordinal_clock(monkeypatch):
    h,_=hourly40(4);calls=[]
    def source(mode,*args):
        assert mode=='razrabotka';calls.append(mode);return h
    monkeypatch.setattr(T.D3,'read_hourly',source)
    monkeypatch.setattr(T.D,'read_imoex',lambda mode,*args:pd.Series(100.,index=pd.bdate_range('2020-01-02',periods=4)))
    monkeypatch.setattr(T.D,'read_rate',lambda mode,*args:pd.Series(0.,index=pd.date_range('2019-01-01','2020-01-10')))
    mk,rate=T.market40()
    assert calls==['razrabotka'] and np.array_equal(mk.ref['time40']['AFLT']['h1_ts'],h.datetime.values)


def test_gap_uses_previous_completed_atr_and_first_daily_h1_open_only():
    import cel_sel40 as S
    import cel_grid40 as G
    h,days=hourly40(40);mk=from_hourly(h);pt=G.make40('G40C',28,50)
    day=days[35].to_datetime64().astype('datetime64[D]')
    bars=mk.bars['H4']['AFLT'];ix=np.flatnonzero(bars.day==day)
    expected=S.gap_for_bar(mk,pt,'AFLT',int(ix[0]))
    assert expected[0]
    for bar in ix:assert S.gap_for_bar(mk,pt,'AFLT',int(bar))==expected
    # Current daily OHLC/ATR never contributes to this feature.
    bad=copy.deepcopy(mk);db=bad.bars['D']['AFLT'];j=np.searchsorted(db.days,day)
    db.h[j:]=10000;db.l[j:]=.01;db.c[j:]=9000
    assert S.gap_for_bar(bad,pt,'AFLT',int(ix[0]))==expected
    # Later H1 opens and a misleading H4 open cannot replace the observed first H1.
    bad=copy.deepcopy(mk);hb=bad.bars['H1']['AFLT'];first=np.searchsorted(hb.day,day)
    hb.o[first+1:]=10000;bad.bars['H4']['AFLT'].o[ix]=10000
    for bar in ix:assert S.gap_for_bar(bad,pt,'AFLT',int(bar))==expected
    # A previous completed ATR change must affect the result.
    bad=copy.deepcopy(mk);bad.bars['H1']['AFLT'].o[first]=mk.bars['D']['AFLT'].c[j-1]+10
    assert not S.gap_for_bar(bad,pt,'AFLT',int(ix[0]))[0]
    bad.bars['D']['AFLT'].h[j:]=10000;bad.bars['D']['AFLT'].l[j:]=.01
    assert not S.gap_for_bar(bad,pt,'AFLT',int(ix[0]))[0]
    bad.bars['H1']['AFLT'].o[first]=mk.bars['D']['AFLT'].c[j-1]-10
    assert S.gap_for_bar(bad,pt,'AFLT',int(ix[0]))[0]
    # No provenance cannot be replaced by a truthy flag.
    for clock in (None,{'proof':True}):
        bad=copy.deepcopy(mk);bad.ref['time40']['AFLT']=clock
        with pytest.raises(ValueError):S.gap_for_bar(bad,pt,'AFLT',int(ix[0]))


def test_gap_mapping_mutations_refuse_even_if_ohlc_and_day_unchanged():
    import cel_sel40 as S
    h,_=hourly40(40);mk=from_hourly(h);bar=100
    for field in ('h1_ts','h4_members','signal_first_ts','signal_last_ts'):
        bad=copy.deepcopy(mk);clock=bad.ref['time40']['AFLT']
        if field=='h4_members':
            v=list(clock[field]);v[bar]=v[bar][::-1];clock[field]=tuple(v)
        elif field=='h1_ts':clock[field][0]+=np.timedelta64(1,'m')
        else:clock[field][bar]+=np.timedelta64(1,'h')
        with pytest.raises(ValueError):S.timing_for_bar(bad,'AFLT',bar)


def test_accepted_overnight_episode_retains_gap_dividend_commission_and_no_late_entry():
    import cel_sel40 as S
    import cel_grid40 as G
    import cel_metr as M
    h,days=hourly40(40);mk=from_hourly(h);pt=G.make40('G40C',28,50)
    b=mk.bars['H4']['AFLT'];start=30*3;later=32*3
    base=np.zeros(len(b.c),bool);base[start:36*3]=True
    mult=np.full(len(base),.5)
    # Large gap on a later day rejects NEW phases only, not the held phase.
    first=np.flatnonzero(mk.bars['H1']['AFLT'].day==b.day[later])[0]
    mk.bars['H1']['AFLT'].o[first]+=50
    q,m=S.filter_states(mk,pt,{'AFLT':(base,mult)})['AFLT']
    assert np.array_equal(q,base) and np.array_equal(m,mult)
    b.o[later]+=50;b.c[later]+=50;b.div=np.zeros(len(b.c));b.div[later]=5
    wanted=M.bar_series(b,base*mult);got=M.bar_series(b,q*m)
    for key in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(got[key],wanted[key])
    assert wanted['cost'].sum()>0 and np.abs(wanted['g_close']).sum()>0
    rejected=np.zeros_like(base);rejected[later:36*3]=True
    q,m=S.filter_states(mk,pt,{'AFLT':(rejected,mult)})['AFLT']
    assert not q.any()  # A later benign day never re-enters this original phase.


@pytest.mark.parametrize('w',[14,28])
def test_previous_atr_wilder_seed_excludes_tr0_and_current_session(w):
    import cel_sel40 as S
    import cel_grid40 as G
    h,days=hourly40(w+3)
    h[['open','close']]=100.;h.high=105.;h.low=95.
    h.loc[h.datetime.dt.normalize()==days[0],['high','low']]=[200.,1.]
    current=h.datetime.dt.normalize()==days[w+1]
    first=h.index[current][0];h.loc[first,['open','high']]=[110.,110.]
    mk=from_hourly(h);pt=G.make40('G40C',w,100)
    ix=np.flatnonzero(mk.bars['H4']['AFLT'].day==days[w+1].to_datetime64().astype('datetime64[D]'))[0]
    assert S.gap_for_bar(mk,pt,'AFLT',int(ix))[0]  # 10/10 == 1, exact boundary.
    assert not S.gap_for_bar(mk,G.make40('G40C',w,50),'AFLT',int(ix))[0]
    # Before ATR indexW exists, the previous completed session has no seed.
    assert S.gap_for_bar(mk,pt,'AFLT',int(ix-3))==(False,'history')
    # Current range cannot lower a 0.55 gap below the 0.5 limit.
    mk.bars['H1']['AFLT'].o[first]=105.5
    db=mk.bars['D']['AFLT'];db.h[w+1]=1000;db.l[w+1]=1.
    assert not S.gap_for_bar(mk,G.make40('G40C',w,50),'AFLT',int(ix))[0]


def test_private_loader_mode_and_authorization_validated_before_any_io(monkeypatch):
    seen=[]
    for module,key in ((T.D3,'read_hourly'),(T.D,'read_imoex'),(T.D,'read_rate')):
        monkeypatch.setattr(module,key,lambda *a,**k:seen.append('unexpected read'))
    with pytest.raises((ValueError,KeyError)):T.load_market40('unknown-mode')
    with pytest.raises(PermissionError):T.load_market40('vorota')
    assert seen==[]
    assert D.last_day('razrabotka')==pd.Timestamp('2021-12-30')
    with D.gate():assert D.last_day('vorota')==pd.Timestamp('2026-02-03')


def test_actual_readers_receive_arrow_cutoffs_before_load_no_full_read_then_clip(tmp_path,monkeypatch):
    h,days=hourly40(4);paths=[tmp_path/n for n in ('hourly','index','rate')];calls=[]
    frames={str(paths[0]):h,str(paths[1]):pd.DataFrame({'begin':days.strftime('%Y-%m-%d 18:00:00'),'close':100.}),
            str(paths[2]):pd.DataFrame({'date':[pd.Timestamp('2019-01-01')],'value':[8.]})}
    expected_day=[pd.Timestamp('2021-12-31')]
    def read(path,*args,**kw):
        p=str(path);assert p in frames
        col,op,limit=kw['filters'][0]
        assert op=='<' and col=={'hourly':'datetime','index':'begin','rate':'date'}[path.name]
        expected=expected_day[0].strftime('%Y-%m-%d') if col=='begin' else expected_day[0]
        assert limit==expected
        calls.append((path.name,col,op,str(limit)));return frames[p].copy(deep=True)
    monkeypatch.setattr(pd,'read_parquet',read)
    a=T.load_market40('razrabotka',*paths)
    assert len(calls)==3 and a.last==pd.Timestamp('2021-12-30')
    expected_day[0]=pd.Timestamp('2026-02-04')
    with D.gate():b=T.load_market40('vorota',*paths)
    assert len(calls)==6 and b.last==pd.Timestamp('2026-02-03')
    # A source violating its filter must fail, never silently clip after full reading.
    expected_day[0]=pd.Timestamp('2021-12-31')
    broken=h.copy();broken.loc[0,'datetime']=pd.Timestamp('2022-01-01T10:00:00')
    frames[str(paths[0])]=broken
    with pytest.raises(RuntimeError):T.load_market40('razrabotka',*paths)


def test_observed_nonfinite_open_is_source_failure_not_normal_atr_rejection():
    import cel_sel40 as S
    import cel_grid40 as G
    h,days=hourly40(35);mk=from_hourly(h);pt=G.make40('G40C',28,100)
    day=days[32].to_datetime64().astype('datetime64[D]');bar=int(np.flatnonzero(mk.bars['H4']['AFLT'].day==day)[0])
    first=int(np.flatnonzero(mk.bars['H1']['AFLT'].day==day)[0])
    mk.bars['H1']['AFLT'].o[first]=np.nan
    with pytest.raises(ValueError):S.gap_for_bar(mk,pt,'AFLT',bar)


def test_full_positions_prefix_survives_intraday_later_h1_and_future_references():
    import cel_sel25 as A25
    import cel_grid40 as G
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
    for p in (G.make40('G40A',5,42),G.make40('G40B',126,21),G.make40('G40C',28,100)):
        a,b=A25.positions25(mk,p,{}),A25.positions25(bad,p,{})
        for t in D.TICKERS:
            clock=mk.ref['time40'][t]
            keep=clock['signal_last_ts']<=np.datetime64(boundary)
            assert np.array_equal(a[t][keep],b[t][keep])
            active |= bool(np.any(a[t][keep]))
            old=M.bar_series(mk.bars['H4'][t],a[t]);new=M.bar_series(bad.bars['H4'][t],b[t])
            prior=mk.bars['H4'][t].days<np.datetime64(boundary.date())
            for k in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(old[k][prior],new[k][prior])
    assert active
