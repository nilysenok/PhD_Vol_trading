"""Round40 synthetic grid, ranking, SMA episodes and original17 contracts."""
import sys,copy,subprocess,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path.insert(0,str(ROOT/'scripts/trend'));sys.path.insert(0,str(ROOT/'tests'))
import cel_grid39 as G39
import cel_grid40 as G
import cel_sel40 as S
import cel_select40 as PICK
import cel_sel25 as A25
import cel_sel12 as A12
import cel_dannye as D
import cel_metr as M
from test_trend_cel import caught

SPEC={'G40A':((5,8),(42,63)),'G40B':((63,126),(10,21)),'G40C':((14,28),(50,100))}


def canonical(f,a,b,suffix='+dv'):
    n=G.S4X[:-3]
    if f=='G40A':n=n.replace('ch126a63top3',f'ch126{(".42" if b==42 else "")}a{b}top{a}')
    else:n=n.replace('+mf100e50',f'+{("smre"+str(a)+"k"+str(b)) if f=="G40B" else ("gape"+str(a)+"z"+str(b))}+mf100e50')
    return n+suffix


def test_grid40_exact24_names_strict_canonical_suffixes_and_rectangles():
    pts=G.krug40();old=G39.all_by_name39()
    names=[canonical(f,a,b) for f,(aa,bb) in SPEC.items() for a in aa for b in bb]
    assert [p.name for p in pts]==names+[n[:-3] for n in names]
    assert len(set(p.name for p in pts))==24 and not set(names)&set(old)
    assert set(G.FAMILY_RU40)==set(SPEC) and G.S4X not in names
    for f,(aa,bb) in SPEC.items():
        for a in aa:
            for b in bb:
                pt=G.make40(f,a,b);assert pt.name==canonical(f,a,b)
                parsed=G.parse_name(pt.name)
                for suffix in ('+dv','','+exd'):
                    name=canonical(f,a,b,suffix)
                    assert G.parse_name(name)[:-1]==parsed[:-1] and G.parse_name(name)[-1]==suffix
                    expected=[canonical(f,x,y,suffix) for x in aa for y in bb if ((x!=a)+(y!=b)==1)]
                    assert set(G.neighbours_names(name))==set(expected) and len(expected)==2
    for name in (canonical('G40A',5,63).replace('ch126a63','ch126.63a63'),
                 canonical('G40A',5,42).replace('a42','a63'),canonical('G40B',63,10)+'x',
                 canonical('G40C',14,50).replace('z50','z5'),canonical('G40C',14,50)[:-3]+'XYZ'):
        with pytest.raises(ValueError):G.parse_name(name)


def test_catalog_is_immutable_through_public_returns():
    old=G39.all_by_name39();first=G.all_by_name40();expected=set(first)
    first.pop(G.S4X);first['poison']=next(iter(old.values()))
    after=G.all_by_name40()
    assert set(after)==expected and all(after[n]==p for n,p in old.items())


def sma_oracle(c,w,k):
    out=np.zeros(len(c),bool)
    for i in range(w+k-1,len(c)):
        both=np.asarray(c[i-w-k+1:i+1])
        if np.isfinite(both).all():
            now=sum(c[i-w+1:i+1])/w;past=sum(c[i-k-w+1:i-k+1])/w
            out[i]=c[i]>now and now>past
    return out


def rank_oracle(mk,f,window):
    near=[];mom=[];absolute=[]
    for t in D.TICKERS:
        b=mk.bars['D'][t];i=np.searchsorted(b.days,f)-1
        near.append(b.c[i]/max(b.c[i-125:i+1]) if i>=125 else np.nan)
        mom.append(np.log(b.c[i]/b.c[i-window]) if i>=window else np.nan)
        if i>=window:
            dates=pd.date_range(pd.Timestamp(b.days[i-window])+pd.Timedelta(days=1),pd.Timestamp(b.days[i]))
            r=mk.rate.reindex(dates).ffill().bfill().values
            absolute.append(b.c[i]/b.c[i-window]-1>np.expm1(sum(np.log1p(r/365))))
        else:absolute.append(False)
    near,mom=np.array(near),np.array(mom);ok=np.isfinite(near)&np.isfinite(mom);ids=np.flatnonzero(ok)
    score=np.full(17,-np.inf)
    for j in ids:
        score[j]=sum((sum(x[ids]<x[j])+(sum(x[ids]==x[j])-1)/2)/(len(ids)-1) if len(ids)>1 else 1. for x in (near,mom))/2
    return score,np.array(absolute)


def test_s50_wide_allocator_has_no_anchor_no_replacement_and_cap50():
    for n in (5,8):
        sig=np.zeros((4,17),bool)
        sig[0,:n]=True;sig[1,0]=True;sig[2,[0,1]]=True;sig[3,n:n+2]=True
        held=A12._alloc(sig,np.zeros(4,np.int64),np.arange(17,dtype=np.int64)[None,:],n,n,False)
        expected=[list(range(n)),[0],[0,1],[]]
        assert [np.flatnonzero(r).tolist() for r in held]==expected
        w=A12.hold_weight(held.sum(axis=1),'S50',n)[:,None]*held/17
        assert np.all(w.sum(axis=1)<=1+1e-12) and w[1,0]==.5 and np.all(w[2,:2]==.5)
        assert np.all(w[~held]==0) and np.count_nonzero(w[3])==0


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


def table40():
    pts=G.krug40();rows=[]
    for i,p in enumerate(pts):
        rows.append(dict(num=i+1,name=p.name,fam=p.fam,sharpe=1.2,sharpe_h1=1.1,sharpe_h2=1.3,sharpe_next=1.2,
                         admitted=True,wr=55*16/17,wr_t=55.,mera_k=0.,K_k=0.,ret_k=20.,lag_sharpe=0.,lag_dd=0.))
    return pd.DataFrame(rows)


def check_sidecar():
    df=table40();original=df.copy(deep=True)
    out=PICK.selection40(df,51.9)
    assert (out.wr_orig==df.wr).all() and (out.wr_t==55).all()
    assert not out.orig_goals_met.any() and not out.eligible.any()
    assert np.allclose(out.mera_orig_k,(52.2-55*16/17)/52.2)
    assert out.reason.str.contains('orig17 below control').all()
    pd.testing.assert_frame_equal(df,original)


def test_sidecar_orig_criterion_does_not_change_old_columns_and_wr_t_mutant_caught(monkeypatch):
    check_sidecar();real=PICK.selection40
    def wrong(df,c,orig_values=None):
        return real(df.assign(wr=df.wr_t),c,orig_values)
    monkeypatch.setattr(PICK,'selection40',wrong)
    assert caught(check_sidecar)


def test_rectangular_k_uses_orig_self_and_two_edges_and_diagonal_mutant_caught(monkeypatch):
    df=table40();df.wr=np.linspace(45,57,len(df))
    def check():
        out=PICK.selection40(df,45).set_index('name')
        by=df.set_index('name')
        for p in G.krug40():
            kind,w,q,suffix=G.parse_name(p.name)
            hood=[n for n in df.name if G.parse_name(n)[0]==kind and G.parse_name(n)[3]==suffix
                  and ((G.parse_name(n)[1]!=w)+(G.parse_name(n)[2]!=q)==1)]
            assert len(hood)==2
            names=[p.name,*hood];expected=np.mean([max(0,(52.2-by.loc[n,'wr'])/52.2) for n in names])
            assert out.loc[p.name,'K_orig_k']==pytest.approx(expected)
    check();real=G.neighbours_names
    def diagonal(n):
        kind,_,_,suffix=G.parse_name(n)
        return [x.name[:-3]+suffix for x in G.dv_points() if G.parse_name(x.name)[0]==kind and x.name[:-3]+suffix!=n]
    monkeypatch.setattr(G,'neighbours_names',diagonal)
    assert caught(check)


def test_original_selection_conditions_before_u6_and_no_diagnostic_substitution():
    df=table40();df.wr=53.;df.sharpe_h1=1.1
    a,b,c,d=G.family_nodes('G40A')
    df.loc[df.name==a,['wr','K_k']]=[51.8,0.]  # good wr_t, below exact base orig.
    df.loc[df.name==b,'sharpe_h1']=.8
    df.loc[df.name==c,'ret_k']=14.
    side=PICK.selection40(df,51.9);side['wr_without_lt30']=100.
    named,none,dropped=PICK.select40(side)
    assert named['G40A']==d and a not in named.values()




def test_legacy_close_next_arrays_and_scale_equal_frozen_pre40_implementation(monkeypatch):
    import cel_run13 as R13
    import cel_grid37 as G37
    from test_trend_cel37 import wp_market
    mk=wp_market(n=560)
    source=subprocess.check_output(['git','show','17d819d68:scripts/trend/cel_sel25.py'],cwd=ROOT)
    module=types.ModuleType('legacy_before40');module.__file__=str(ROOT/'scripts/trend/cel_sel25.py')
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    points=[G37.all_by_name37()[n] for n in (G.S4X,G37.family_nodes('G7B')[0])]
    with monkeypatch.context() as m:
        m.setattr(R13,'S25',module);expected=[R13.wides_on(mk,p,{}) for p in points]
    for p,pair in zip(points,expected):
        for a,b in zip(pair,R13.wides_on(mk,p,{})):
            assert a.scale==b.scale and all(np.array_equal(getattr(a,k),getattr(b,k)) for k in ('P','G','C','E','M'))




def check_rank40():
    from test_trend_cel37 import wp_market
    import cel_sel16 as RANK
    mk=wp_market(n=320,seed=140)
    different_rank=different_abs=False
    for n in (5,8):
        for window in (42,63):
            pt=G.make40('G40A',n,window)
            assert pt.la==window and pt.cr==(42 if window==42 else 0)
            assert pt.ch==126 and pt.o('top')==n and pt.wm=='S50'
            _,firsts,orders,flags=A25.review25(mk,pt,{})
            for f,order,ok in zip(firsts,orders,flags):
                if np.searchsorted(mk.cal['D'],f)<130:continue
                expected,absolute=rank_oracle(mk,f,window)
                actual=A25.scores25(mk,pt,f)
                assert np.allclose(actual,expected)
                assert np.array_equal(ok,absolute)
                assert np.array_equal(order[:17],np.argsort(-expected,kind='stable'))
                other,otherabs=rank_oracle(mk,f,105-window)
                different_rank |= not np.array_equal(np.argsort(-expected,kind='stable'),np.argsort(-other,kind='stable'))
                different_abs |= not np.array_equal(absolute,otherabs)
    assert different_rank and different_abs


def test_rank42_both_momentum_and_absolute_filter_use42_not63():
    check_rank40()


def test_rank42_mutating_only_one_window_is_detected(monkeypatch):
    from dataclasses import replace
    real=G.make40
    for field in ('cr','la'):
        def wrong(f,a,b,field=field):
            p=real(f,a,b)
            return replace(p,**{field:63 if field=='la' else 0}) if f=='G40A' and b==42 else p
        with monkeypatch.context() as m:
            m.setattr(G,'make40',wrong)
            assert caught(check_rank40)


def test_renderer_long_names_tables60_and_never_uses_active_only_victory(monkeypatch):
    import cel_doc40 as DOC
    monkeypatch.setattr(DOC.KAL,'dev_factor',lambda:1.1)
    df=table40().assign(expo=40.,tpy_k=10.,dd=-15.,dd_port=-10.,ret_next=30.)
    pick=PICK.selection40(df,51.9)
    individual=[dict(ticker=t,days=40 if j<16 else 0,wr_orig_ticker=55. if j<16 else 0.) for j,t in enumerate(D.TICKERS)]
    years={str(y):dict(episodes=1,rejected=1,blocked_days=1,blocked_positive_pct=50.,
                      reasons={'history':0,'invalid':0,'threshold':1}) for y in range(2015,2022)}
    stats={n:dict(individual=individual,sharpe_calendar=1.2,commission_total_pct=1.,base_net_correlation=.8,
                  exact_base_duplicate=False,episode_diagnostics={'T':years},nominal_legacy_scale=17/3,actual_bar_weight_max=.5,actual_bar_weight_sum_max=1.,time_proof='synthetic H1 provenance only; no measured exact close') for n in df.name}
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




def test_u6_near_duplicate_reserve_exact_boundary_and_exhaustion(monkeypatch):
    df=table40();df.wr=53.
    side=PICK.selection40(df,51.9)
    named,_,_=PICK.select40(side);first=named['G40A']
    path_of=lambda n:Path('/tmp')/n
    monkeypatch.setattr(PICK.DOC14,'overlap',lambda a,b:(.99,.99) if a.name==first else (.98,1.))
    reserve,none,dropped=PICK.select40(side,opened=['old metadata only'],path_of=path_of)
    assert reserve['G40A']!=first and any(x[0]==first for x in dropped)
    monkeypatch.setattr(PICK.DOC14,'overlap',lambda a,b:(.989999,1.))
    assert PICK.select40(side,opened=['old'],path_of=path_of)[0]['G40A']==first
    monkeypatch.setattr(PICK.DOC14,'overlap',lambda a,b:(.99,.99))
    selected,none,dropped=PICK.select40(side,opened=['old'],path_of=path_of)
    assert selected=={} and set(none)==set(SPEC) and len(dropped)==12
