"""Independent round39 contracts. Synthetic only, existing tests untouched."""
import sys
import copy
import subprocess
import types
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path.insert(0,str(ROOT/'scripts/trend'));sys.path.insert(0,str(ROOT/'tests'))
import cel_grid38 as G38
import cel_grid39 as G
import cel_sel39 as S
import cel_select39 as PICK
import cel_sel25 as ALLOC
import cel_metr as M
import cel_dannye as D
from test_trend_cel import caught


def test_grid24_unique_strict_roundtrip_and_two_edge_neighbours():
    pts=G.krug39();old=G38.all_by_name38()
    assert set(G.FAMILY_RU39)=={'G9A','G9B','G9D'}
    assert len(pts)==len(set(p.name for p in pts))==24
    assert len(G.dv_points())==12 and not set(p.name for p in pts)&set(old)
    assert G.S4X not in {p.name for p in pts}
    for p in pts:
        kind,w,q,suffix=G.parse_name(p.name)
        assert (kind,w,q)==(p.quality_kind,p.quality_window,p.quality_level)
        assert p.wp==p.eq==p.xu==p.wp_win==p.wp_level_pct==0
        nb=G.neighbours_names(p.name)
        assert len(nb)==2 and len(set(nb))==2
        for n in nb:
            k,a,b,s=G.parse_name(n)
            assert k==kind and s==suffix and ((a!=w)+(b!=q)==1)
        if p.name.endswith('+dv'):
            twin=p.name[:-3]+'+exd'
            assert G.parse_name(twin)==(kind,w,q,'+exd') and twin in G.all_by_name39()
    for fam,(_,ws,qs) in G.SPECS.items():
        assert len(G.family_nodes(fam))==4
        for w in ws:
            for q in qs:
                assert G.make39(fam,w,q).name in G.family_nodes(fam)
    valid=G.dv_points()[0].name
    for n in (valid+'x',valid.replace('adxe14q20','adxe15q20'),valid[:-3]+'XYZ',G.S4X):
        with pytest.raises(ValueError):G.parse_name(n)


def test_public_catalog_mutations_never_poison_cached_legacy_or_future_names(monkeypatch):
    def check():
        first=G.all_by_name39();legacy=first[G.S4X];names=set(first)
        first.pop(G.S4X);first['poison']=legacy
        second=G.all_by_name39()
        assert set(second)==names and second[G.S4X]==legacy and second is not first
        assert G.make39('G9A',14,20).name in second
    check();real=G.all_by_name39;shared=real()
    with monkeypatch.context() as m:
        m.setattr(G,'all_by_name39',lambda:shared)
        assert caught(check)


def oracle_wilder(values,w,start=1):
    out=np.full(len(values),np.nan); first=start+w-1
    if first<len(values):
        out[first]=sum(values[start:first+1])/w
        for i in range(first+1,len(values)):out[i]=out[i-1]+(values[i]-out[i-1])/w
    return out


def oracle_adx(h,l,c,w):
    tr=np.full(len(c),np.nan);p=tr.copy();m=tr.copy()
    for i in range(1,len(c)):
        tr[i]=max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1]))
        a,b=h[i]-h[i-1],l[i-1]-l[i]
        p[i]=a if a>max(b,0) else 0.;m[i]=b if b>max(a,0) else 0.
    a,b,d=[oracle_wilder(x,w) for x in (tr,p,m)]
    dx=np.full(len(c),np.nan)
    for i in range(w,len(c)):
        plus=100*b[i]/a[i] if a[i] else 0.;minus=100*d[i]/a[i] if a[i] else 0.
        dx[i]=100*abs(plus-minus)/(plus+minus) if plus+minus else 0.
    return oracle_wilder(dx,w,start=w)


def test_dm_ties_true_range_invalid_and_wilder_known_recurrence():
    tr,p,m=S.tr_dm([10,12],[5,3],[7,8])
    assert tr[1]==9 and p[1]==m[1]==0
    bad=S.tr_dm([10,2],[5,3],[7,8])[0]
    assert np.isnan(bad[1])
    x=np.array([np.nan,2.,4.,6.,8.])
    assert np.allclose(S.wilder(x,2),[np.nan,np.nan,3.,4.5,6.25],equal_nan=True)


@pytest.mark.parametrize('w',[14,28])
def test_adx_seed_flat_and_monotonic_trend(w):
    c=np.arange(100,dtype=float)+100
    a=S.adx(c+1,c-1,c,w)
    assert np.isnan(a[:2*w-1]).all() and np.all(a[2*w-1:]==100)
    flat=np.full(100,100.)
    z=S.adx(flat,flat,flat,w)
    assert np.isnan(z[:2*w-1]).all() and np.all(z[2*w-1:]==0)


def check_adx():
    c=100+np.cumsum(np.random.default_rng(39).normal(.2,2,200))
    for w in (14,28):
        assert np.allclose(S.adx(c+1,c-1,c,w),oracle_adx(c+1,c-1,c,w),equal_nan=True,atol=1e-10)


def test_adx_wilder_sma_mutation_and_no_reset(monkeypatch):
    check_adx()
    def sma(x,w,start=1):
        out=pd.Series(x).rolling(w).mean().values;out[:start+w-1]=np.nan;return out
    monkeypatch.setattr(S,'wilder',sma)
    assert caught(check_adx)


def test_ema_seed_recursive_atr_units_and_invalid_range():
    c=np.arange(70,dtype=float)+100
    e=S.ema20(c)
    assert np.isnan(e[:19]).all() and e[19]==109.5 and e[20]==110.5
    for i in range(20,len(c)):assert e[i]==pytest.approx((2*c[i]+19*e[i-1])/21)
    for w in (14,28):
        expected=(c-e)/oracle_wilder(np.r_[np.nan,np.full(69,2.)],w)
        assert np.allclose(S.ema_distance(c+1,c-1,c,w),expected,equal_nan=True)
    flat=np.full(70,100.)
    assert np.isnan(S.ema_distance(flat,flat,flat,14)).all()


def check_thresholds(monkeypatch):
    for fam in G.SPECS:
        kind,ws,qs=G.SPECS[fam]
        for w in ws:
            for q in qs:
                pt=G.make39(fam,w,q);level=q/(10 if kind=='ema' else 100 if kind in ('vol','clv') else 1)
                vals=np.array([level-1e-8,level,level+1e-8,np.nan,-1.])
                monkeypatch.setattr(S,'indicator',lambda b,p,v=vals:(v,0))
                got,why,_=S.admission_days(SimpleNamespace(),pt)
                expected=[True,True,False,False,True] if kind=='ema' else [False,True,True,False,False]
                assert got.tolist()==expected and why[3]=='invalid'


def test_threshold_inclusive_negative_ema_and_unit_mutants(monkeypatch):
    check_thresholds(monkeypatch)
    real=S.admission_days
    for mutant in ('strict','ema15'):
        with monkeypatch.context() as m:
            def wrong(b,p,mutant=mutant):
                v,_=S.indicator(b,p);level=p.quality_level/(100 if p.quality_kind in ('vol','clv') else 10 if p.quality_kind=='ema' else 1)
                if mutant=='ema15' and p.quality_kind=='ema':level=p.quality_level
                ok=np.isfinite(v)&((v<level if mutant=='strict' else v<=level) if p.quality_kind=='ema' else (v>level if mutant=='strict' else v>=level))
                return ok,np.where(ok,'accepted','invalid'),v
            m.setattr(S,'admission_days',wrong)
            assert caught(check_thresholds,m)


def test_retired_volume_proposal_cannot_enter_the_active_indicator_dispatch():
    # Pre-AMEND1 volume tests are preserved in PRE_AMEND1_core.py.
    old_pt=SimpleNamespace(quality_kind='vol',quality_window=20,quality_level=100)
    with pytest.raises(ValueError):S.indicator(SimpleNamespace(v=np.ones(30)),old_pt)


def episode_fixture():
    days=np.datetime64('2020-12-29')+np.arange(5)
    b=np.array([0,1,1,1,0,1,1,0,1,1],bool);m=np.array([1,.5,.5,.5,1,1,1,1,.5,.5])
    return b,m,np.repeat(days,2),days,np.array([True,True,True,False,True]),np.array(['accepted','accepted','accepted','threshold','accepted'])


def check_episode():
    b,m,bd,dd,a,r=episode_fixture();q,m2,_=S.episode_filter(b,m,bd,dd,a,r)
    # First episode lacks completed day; second starts day2 using accepted day1;
    # third starts day4 using rejected day3 and cannot recover on allowed day4.
    assert q.tolist()==[False,False,False,False,False,True,True,False,False,False]
    assert np.array_equal(m,m2)


def test_episode_rejected_phase_no_midphase_open_and_multiplier_preserved(monkeypatch):
    check_episode()
    def each_bar(b,m,bd,dd,a,r):
        ix=np.searchsorted(dd,bd)-1;ok=(ix>=0)&a[np.maximum(ix,0)]
        return b&ok,m.copy(),np.full(len(b),'bad')
    monkeypatch.setattr(S,'episode_filter',each_bar)
    assert caught(check_episode)


def test_episode_lookup_is_strictly_previous_day_and_no_current_mutant(monkeypatch):
    b,m,bd,dd,a,r=episode_fixture()
    expected=S.episode_filter(b,m,bd,dd,a,r)[0]
    # Altering today's/future daily quality cannot change the episode admission today.
    for day in dd:
        altered=a.copy();altered[dd>=day]=~altered[dd>=day]
        got=S.episode_filter(b,m,bd,dd,altered,r)[0]
        assert np.array_equal(got[bd<=day],expected[bd<=day])
    real=S.episode_filter
    monkeypatch.setattr(S,'episode_filter',lambda b,m,bd,dd,a,r:real(b,m,bd+np.timedelta64(1,'D'),dd,a,r))
    assert caught(check_episode)


def test_passing_episode_no_place_reset_and_preserves_every_original_weight():
    b,m,bd,dd,a,r=episode_fixture();a[:]=True
    q,got,_=S.episode_filter(b,m,bd,dd,a,r)
    # Missing history at phase inception blocks that entire first phase,
    # even once yesterday's indicator becomes available on the following day.
    assert q.tolist()==[False,False,False,False,False,True,True,False,True,True]
    assert np.array_equal(got,m)
    assert not np.shares_memory(got,m)
    # Place changes have no input to the episode filter and cannot rearm rejection.
    rejected=S.episode_filter(b,m,bd,dd,~a,r)[0]
    assert not rejected.any()


def small_wide():
    n=40;pos=np.ones((n,17));pos[:,-1]=0
    gross=np.repeat(np.r_[np.full(22,.01),np.full(18,-.01)][:,None],17,axis=1);gross[:,-1]=0
    zero=np.zeros_like(pos)
    return M.Wide(np.datetime64('2020-01-01')+np.arange(n),pos,gross,zero,zero,zero,np.ones_like(pos,bool))


def test_orig17_share_zero_position_ticker_is_not_active_denominator():
    w=small_wide();got=PICK.orig_share(w,np.ones(40,bool))
    assert got==pytest.approx(55*16/17) and got<52.2
    assert 55>=52.2  # corrected active-only share would be a false victory here.
    w.M[:,-1]=False
    with pytest.raises(ValueError):PICK.orig_share(w,np.ones(40,bool))


def table39():
    pts=G.krug39();rows=[]
    for i,p in enumerate(pts):
        rows.append(dict(num=i+1,name=p.name,fam=p.fam,sharpe=1.2,sharpe_h1=1.1,sharpe_h2=1.3,sharpe_next=1.2,
                         admitted=True,wr=55*16/17,wr_t=55.,mera_k=0.,K_k=0.,ret_k=20.,lag_sharpe=0.,lag_dd=0.))
    return pd.DataFrame(rows)


def check_sidecar():
    df=table39();original=df.copy(deep=True)
    out=PICK.selection39(df,51.9)
    assert (out.wr_orig==df.wr).all() and (out.wr_t==55).all()
    assert not out.orig_goals_met.any() and not out.eligible.any()
    assert np.allclose(out.mera_orig_k,(52.2-55*16/17)/52.2)
    assert out.reason.str.contains('orig17 below control').all()
    pd.testing.assert_frame_equal(df,original)


def test_sidecar_orig_criterion_does_not_change_old_columns_and_wr_t_mutant_caught(monkeypatch):
    check_sidecar();real=PICK.selection39
    def wrong(df,c,orig_values=None):
        return real(df.assign(wr=df.wr_t),c,orig_values)
    monkeypatch.setattr(PICK,'selection39',wrong)
    assert caught(check_sidecar)


def test_rectangular_k_uses_orig_self_and_two_edges_and_diagonal_mutant_caught(monkeypatch):
    df=table39();df.wr=np.linspace(45,57,len(df))
    def check():
        out=PICK.selection39(df,45).set_index('name')
        by=df.set_index('name')
        for p in G.krug39():
            kind,w,q,suffix=G.parse_name(p.name)
            hood=[n for n in df.name if G.parse_name(n)[0]==kind and G.parse_name(n)[3]==suffix
                  and ((G.parse_name(n)[1]!=w)+(G.parse_name(n)[2]!=q)==1)]
            assert len(hood)==2
            names=[p.name,*hood];expected=np.mean([max(0,(52.2-by.loc[n,'wr'])/52.2) for n in names])
            assert out.loc[p.name,'K_orig_k']==pytest.approx(expected)
    check();real=G.neighbours_names
    def diagonal(n):
        kind,_,_,suffix=G.parse_name(n)
        return [x.name[:-3]+suffix for x in G.dv_points() if x.quality_kind==kind and x.name[:-3]+suffix!=n]
    monkeypatch.setattr(G,'neighbours_names',diagonal)
    assert caught(check)


def test_original_selection_conditions_before_u6_and_no_diagnostic_substitution():
    df=table39();df.wr=53.;df.sharpe_h1=1.1
    a,b,c,d=G.family_nodes('G9A')
    df.loc[df.name==a,['wr','K_k']]=[51.8,0.]  # good wr_t, below exact base orig.
    df.loc[df.name==b,'sharpe_h1']=.8
    df.loc[df.name==c,'ret_k']=14.
    side=PICK.selection39(df,51.9);side['wr_without_lt30']=100.
    named,none,dropped=PICK.select39(side)
    assert named['G9A']==d and a not in named.values()


def test_filter_current_daily_hlcv_never_changes_previous_day_lookup():
    # Independent daily vectors change at i; first episode on day_i must use i-1.
    c=100+np.cumsum(np.random.default_rng(42).normal(.2,1,160));days=np.datetime64('2020-01-01')+np.arange(len(c))
    b=SimpleNamespace(h=c+1,l=c-1,c=c,v=np.full(len(c),100.),days=days)
    for fam,(_,ws,qs) in G.SPECS.items():
        pt=G.make39(fam,ws[0],qs[0]);i=120
        before=S.admission_days(b,pt)
        bad=SimpleNamespace(**{k:copy.copy(getattr(b,k)) for k in ('h','l','c','v','days')})
        for k in ('h','l','c','v'):getattr(bad,k)[i:]*=2
        after=S.admission_days(bad,pt)
        q0=S.episode_filter([False,True],[1.,.5],days[i-1:i+1],days,before[0],before[1])
        q1=S.episode_filter([False,True],[1.,.5],days[i-1:i+1],days,after[0],after[1])
        assert np.array_equal(q0[0],q1[0]) and np.array_equal(q0[1],q1[1])


def test_legacy_close_next_arrays_and_scale_equal_frozen_pre39_implementation(monkeypatch):
    import cel_run13 as R13
    import cel_grid37 as G37
    from test_trend_cel37 import wp_market
    mk=wp_market(n=560)
    source=subprocess.check_output(['git','show','17d819d68:scripts/trend/cel_sel25.py'],cwd=ROOT)
    module=types.ModuleType('legacy_before39');module.__file__=str(ROOT/'scripts/trend/cel_sel25.py')
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    points=[G37.all_by_name37()[n] for n in (G.S4X,G37.family_nodes('G7B')[0])]
    with monkeypatch.context() as m:
        m.setattr(R13,'S25',module);expected=[R13.wides_on(mk,p,{}) for p in points]
    for p,pair in zip(points,expected):
        for a,b in zip(pair,R13.wides_on(mk,p,{})):
            assert a.scale==b.scale and all(np.array_equal(getattr(a,k),getattr(b,k)) for k in ('P','G','C','E','M'))


def test_each_quality_family_changes_phases_and_preserves_no_leverage():
    import cel_run13 as R13
    from test_trend_cel37 import wp_market
    mk=wp_market(n=650)
    for db in mk.bars['D'].values():db.v=np.tile([10.,100.,1.,200.,5.],len(db.c)//5+1)[:len(db.c)]
    for fam,(_,ws,qs) in G.SPECS.items():
        changed=False
        for w in ws:
            for q in qs:
                pt=G.make39(fam,w,q);base=S.S22.states22(mk,pt,{})
                filtered=S.filter_states(mk,pt,base)
                changed |= any(not np.array_equal(base[t][0],filtered[t][0]) for t in base)
                assert all(np.array_equal(base[t][1],filtered[t][1]) for t in base)
                for wide in R13.wides_on(mk,pt,{}):
                    assert (abs(wide.P).sum(axis=1)/17).max()<=1+1e-9
        assert changed,fam


def test_renderer_long_names_tables60_and_never_uses_active_only_victory(monkeypatch):
    import cel_doc39 as DOC
    monkeypatch.setattr(DOC.KAL,'dev_factor',lambda:1.1)
    df=table39().assign(expo=40.,tpy_k=10.,dd=-15.,dd_port=-10.,ret_next=30.)
    pick=PICK.selection39(df,51.9)
    individual=[dict(ticker=t,days=40 if j<16 else 0,wr_orig_ticker=55. if j<16 else 0.) for j,t in enumerate(D.TICKERS)]
    years={str(y):dict(episodes=1,rejected=1,blocked_days=1,blocked_positive_pct=50.,
                      reasons={'history':0,'invalid':0,'threshold':1}) for y in range(2015,2022)}
    stats={n:dict(individual=individual,sharpe_calendar=1.2,commission_total_pct=1.,base_net_correlation=.8,
                  exact_base_duplicate=False,episode_diagnostics={'T':years}) for n in df.name}
    text=DOC.build(df,pick,stats,{'wr_orig':51.9,'sha256':'controlled'})
    next_rows=[line for line in text.splitlines() if line.startswith('next дох.кал%')]
    assert len(next_rows)==12 and all(line.split()[-2:]==['33','33'] for line in next_rows)
    assert 'Кандидаты по исходному mean17: нет' in text
    assert all(f'`{p.name}`' in text for p in G.dv_points())
    inside=False
    for line in text.splitlines():
        if line.startswith('```'):inside=not inside
        elif inside:assert len(line)<=60
    assert not inside


def test_market_and_parameter_order_cannot_poison_quality_cache(monkeypatch):
    days=np.datetime64('2020-01-01')+np.arange(160);bar_days=np.repeat(days,2)
    flat=np.full(160,100.);trend=100+.1*np.arange(160)
    raws=SimpleNamespace(days=days,h=flat,l=flat,c=flat,v=np.ones(160))
    dvs=SimpleNamespace(days=days,h=trend,l=trend-2,c=trend,v=np.tile([1.,10.],80))
    mk=lambda d:SimpleNamespace(bars={'D':{'AFLT':d},'H4':{'AFLT':SimpleNamespace(day=bar_days)}})
    b=np.tile([False,True,True,True],80);mult=np.full(320,.5);base={'AFLT':(b,mult)}
    real=S.admission_days
    def check():
        changed=False
        for pt in G.dv_points()+G.dv_points()[::-1]:
            answers=[]
            for daily in (raws,dvs,raws):
                allowed,reasons,_=real(daily,pt)
                expected=S.episode_filter(b,mult,bar_days,days,allowed,reasons)
                got=S.filter_states(mk(daily),pt,base)['AFLT']
                assert np.array_equal(expected[0],got[0]) and np.array_equal(mult,got[1])
                answers.append(got[0])
            changed |= not np.array_equal(answers[0],answers[1])
        assert changed
    check();cache={}
    def bad(daily,pt):
        key=(pt.quality_kind,pt.quality_window,pt.quality_level)
        if key not in cache:cache[key]=real(daily,pt)
        return cache[key]
    monkeypatch.setattr(S,'admission_days',bad)
    assert caught(check)


def test_amend1_volume_tokens_are_inactive_not_new_trials():
    with pytest.raises(ValueError):G.make39('G9C',20,100)
    for w in (20,60):
        for q in (100,150):
            for suffix in ('+dv','','+exd'):
                stem=G.S4X[:-3].replace('+mf100e50',f'+vle{w}q{q}+mf100e50')
                with pytest.raises(ValueError):G.parse_name(stem+suffix)
    assert all(p.quality_kind!='vol' and p.fam not in ('G9C','G9C0') for p in G.krug39())


def check_clv_known():
    h=np.full(4,2.);l=np.zeros(4);c=np.array([0.,1.,2.,1.])
    assert np.array_equal(S.close_location(h,l,c,1),[0.,.5,1.,.5])
    assert np.allclose(S.close_location(h,l,c,3),[np.nan,np.nan,.5,2/3],equal_nan=True)
    assert S.close_location([2.],[2.],[2.],1)[0]==.5


def check_bad_clv():
    for h,l,c in [(0.,1.,.5),(1.,0.,1.1),(1.,0.,-.1),(2.,2.,1.),
                  (np.nan,0.,0.),(1.,np.inf,0.),(1.,0.,np.nan)]:
        rejected=False
        try:S.close_location([h],[l],[c],1)
        except ValueError:rejected=True
        assert rejected,(h,l,c)


def test_clv_exact_window_flat_valid_and_bad_ohlc_fail_family():
    check_clv_known();check_bad_clv()
    pt=G.make39('G9D',3,75)
    b=SimpleNamespace(h=np.full(3,4.),l=np.zeros(3),c=np.array([2.,3.,4.]))
    allow,why,values=S.admission_days(b,pt)
    assert allow.tolist()==[False,False,True] and values[2]==.75 and list(why[:2])==['history','history']


def test_clv_partial_window_and_silent_clamp_mutants_caught(monkeypatch):
    with monkeypatch.context() as m:
        def partial(h,l,c,w):
            daily=(np.asarray(c)-np.asarray(l))/(np.asarray(h)-np.asarray(l))
            return pd.Series(daily).rolling(w,min_periods=1).mean().values
        m.setattr(S,'close_location',partial)
        assert caught(check_clv_known)
    with monkeypatch.context() as m:
        def clamp(h,l,c,w):
            values=np.clip((np.asarray(c)-np.asarray(l))/(np.asarray(h)-np.asarray(l)),0,1)
            return pd.Series(values).rolling(w).mean().values
        m.setattr(S,'close_location',clamp)
        assert caught(check_bad_clv)


def test_clv_previous_day_equality_and_whole_phase_not_daily_mask(monkeypatch):
    days=np.datetime64('2020-01-01')+np.arange(5)
    pt=G.make39('G9D',1,75)
    b=SimpleNamespace(h=np.full(5,4.),l=np.zeros(5),c=np.array([2.,2.,3.,4.,4.]))
    allow,why,_=S.admission_days(b,pt)
    base=np.array([0,1,1,1,0,1,1,0,1,1],bool);bd=np.repeat(days,2);mult=np.full(10,.5)
    q,m,_=S.episode_filter(base,mult,bd,days,allow,why)
    assert q.tolist()==[False,False,False,False,False,False,False,False,True,True]
    assert np.array_equal(m,mult) and allow[2]  # exact .75 admitted, but only a new phase may use it.
    for fn in (lambda:S.episode_filter(base,mult,bd+np.timedelta64(1,'D'),days,allow,why)[0],
               lambda:base&allow[np.maximum(0,np.searchsorted(days,bd)-1)]):
        assert not np.array_equal(fn(),q)
