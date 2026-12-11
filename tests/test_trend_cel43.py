"""Round43 grid, original17 selection, frozen controls and renderer contracts."""
import sys,copy,subprocess,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path.insert(0,str(ROOT/'scripts/trend'));sys.path.insert(0,str(ROOT/'tests'))
import cel_grid42 as G42
import cel_grid43 as G
import cel_sel43 as S
import cel_select43 as PICK
import cel_sel25 as A25
import cel_sel12 as A12
import cel_dannye as D
import cel_metr as M
from test_trend_cel import caught

SPEC={'G43A':((63,126),(0,2)),'G43B':((10,20),(50,75)),'G43C':((63,126),(5,10))}


def canonical(f,a,b,suffix='+dv'):
    token={'G43A':'tre','G43B':'ove','G43C':'hage'}[f]+str(a)+{'G43A':'q','G43B':'q','G43C':'a'}[f]+str(b)
    return G.S4X[:-3].replace('+mf100e50','+'+token+'+mf100e50')+suffix


def test_grid43_exact24_names_strict_canonical_suffixes_and_rectangles():
    pts=G.krug43();old=G42.all_by_name42()
    names=[canonical(f,a,b) for f,(aa,bb) in SPEC.items() for a in aa for b in bb]
    assert [p.name for p in pts]==names+[n[:-3] for n in names]
    assert len(set(p.name for p in pts))==24 and not set(names)&set(old)
    assert set(G.FAMILY_RU43)==set(SPEC) and G.S4X not in names
    for f,(aa,bb) in SPEC.items():
        for a in aa:
            for b in bb:
                pt=G.make43(f,a,b);assert pt.name==canonical(f,a,b)
                parsed=G.parse_name(pt.name)
                for suffix in ('+dv','','+exd'):
                    name=canonical(f,a,b,suffix)
                    assert G.parse_name(name)[:-1]==parsed[:-1] and G.parse_name(name)[-1]==suffix
                    expected=[canonical(f,x,y,suffix) for x in aa for y in bb if ((x!=a)+(y!=b)==1)]
                    assert set(G.neighbours_names(name))==set(expected) and len(expected)==2
    for name in (canonical('G43A',63,0).replace('tre63','tre64'),
                 canonical('G43B',10,50).replace('q50','q51'),canonical('G43C',63,5)+'x',
                 canonical('G43C',63,5)[:-3]+'XYZ',G.S4X):
        with pytest.raises(ValueError):G.parse_name(name)
    for p in pts:
        assert p.quality_kind==p.q40_kind==p.q41_kind==p.q42_kind=='' and p.wp==p.wp_win==p.wp_level_pct==0



def test_catalog_is_immutable_through_public_returns():
    old=G42.all_by_name42();first=G.all_by_name43();expected=set(first)
    first.pop(G.S4X);first['poison']=next(iter(old.values()))
    after=G.all_by_name43()
    assert set(after)==expected and all(after[n]==p for n,p in old.items())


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


def table43():
    pts=G.krug43();rows=[]
    for i,p in enumerate(pts):
        rows.append(dict(num=i+1,name=p.name,fam=p.fam,sharpe=1.2,sharpe_h1=1.1,sharpe_h2=1.3,sharpe_next=1.2,
                         admitted=True,wr=55*16/17,wr_t=55.,mera_k=0.,K_k=0.,ret_k=20.,lag_sharpe=0.,lag_dd=0.))
    return pd.DataFrame(rows)


def check_sidecar():
    df=table43();original=df.copy(deep=True)
    out=PICK.selection43(df,51.9)
    assert (out.wr_orig==df.wr).all() and (out.wr_t==55).all()
    assert not out.orig_goals_met.any() and not out.eligible.any()
    assert np.allclose(out.mera_orig_k,(52.2-55*16/17)/52.2)
    assert out.reason.str.contains('orig17 below control').all()
    pd.testing.assert_frame_equal(df,original)


def test_sidecar_orig_criterion_does_not_change_old_columns_and_wr_t_mutant_caught(monkeypatch):
    check_sidecar();real=PICK.selection43
    def wrong(df,c,orig_values=None):
        return real(df.assign(wr=df.wr_t),c,orig_values)
    monkeypatch.setattr(PICK,'selection43',wrong)
    assert caught(check_sidecar)


def test_rectangular_k_uses_orig_self_and_two_edges_and_diagonal_mutant_caught(monkeypatch):
    df=table43();df.wr=np.linspace(45,57,len(df))
    def check():
        out=PICK.selection43(df,45).set_index('name')
        by=df.set_index('name')
        for p in G.krug43():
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
    df=table43();df.wr=53.;df.sharpe_h1=1.1
    a,b,c,d=G.family_nodes('G43A')
    df.loc[df.name==a,['wr','K_k']]=[51.8,0.]  # good wr_t, below exact base orig.
    df.loc[df.name==b,'sharpe_h1']=.8
    df.loc[df.name==c,'ret_k']=14.
    side=PICK.selection43(df,51.9);side['wr_without_lt30']=100.
    named,none,dropped=PICK.select43(side)
    assert named['G43A']==d and a not in named.values()




def test_legacy_close_next_arrays_and_scale_equal_frozen_pre43_implementation(monkeypatch):
    import cel_run13 as R13
    import cel_grid37 as G37
    from test_trend_cel37 import wp_market
    mk=wp_market(n=560)
    source=subprocess.check_output(['git','show','17d819d68:scripts/trend/cel_sel25.py'],cwd=ROOT)
    module=types.ModuleType('legacy_before43');module.__file__=str(ROOT/'scripts/trend/cel_sel25.py')
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    points=[G37.all_by_name37()[n] for n in (G.S4X,G37.family_nodes('G7B')[0])]
    with monkeypatch.context() as m:
        m.setattr(R13,'S25',module);expected=[R13.wides_on(mk,p,{}) for p in points]
    for p,pair in zip(points,expected):
        for a,b in zip(pair,R13.wides_on(mk,p,{})):
            assert a.scale==b.scale and all(np.array_equal(getattr(a,k),getattr(b,k)) for k in ('P','G','C','E','M'))




def test_renderer_long_names_tables60_and_never_uses_active_only_victory(monkeypatch):
    import cel_doc43 as DOC
    monkeypatch.setattr(DOC.KAL,'dev_factor',lambda:1.1)
    df=table43().assign(expo=43.,tpy_k=10.,dd=-15.,dd_port=-10.,ret_next=30.)
    pick=PICK.selection43(df,51.9)
    individual=[dict(ticker=t,days=43 if j<16 else 0,wr_orig_ticker=55. if j<16 else 0.) for j,t in enumerate(D.TICKERS)]
    years={str(y):dict(episodes=1,rejected=1,delayed=0,waiting=0,timeouts=0,blocked_days=1,blocked_positive_pct=50.,
                      reasons={'history':0,'invalid':0,'threshold':1,'waiting':0,'timeout':0,'quotes':0,'rate':0}) for y in range(2015,2022)}
    stats={n:dict(individual=individual,sharpe_calendar=1.2,commission_total_pct=1.,base_net_correlation=.8,
                  exact_base_duplicate=False,episode_diagnostics={'T':years},nominal_legacy_scale=17/3,actual_bar_weight_max=.5,actual_bar_weight_sum_max=1.,time_proof='synthetic H1 provenance only; no measured exact close') for n in df.name}
    for v in stats.values():v.update(reference43_provenance={'synthetic':True},reference43_invalid_intervals=2)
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
    df=table43();df.wr=53.
    side=PICK.selection43(df,51.9)
    named,_,_=PICK.select43(side);first=named['G43A']
    path_of=lambda n:Path('/tmp')/n
    monkeypatch.setattr(PICK.DOC14,'overlap',lambda a,b:(.99,.99) if a.name==first else (.98,1.))
    reserve,none,dropped=PICK.select43(side,opened=['old metadata only'],path_of=path_of)
    assert reserve['G43A']!=first and any(x[0]==first for x in dropped)
    monkeypatch.setattr(PICK.DOC14,'overlap',lambda a,b:(.989999,1.))
    assert PICK.select43(side,opened=['old'],path_of=path_of)[0]['G43A']==first
    monkeypatch.setattr(PICK.DOC14,'overlap',lambda a,b:(.99,.99))
    selected,none,dropped=PICK.select43(side,opened=['old'],path_of=path_of)
    assert selected=={} and set(none)==set(SPEC) and len(dropped)==12


def test_raw_best_is_reference_only_under_preregistered43_1():
    df=table43();df.wr=53.;df.sharpe=1.2
    raw=~df.name.str.endswith('+dv');df.loc[raw,'sharpe']=20.
    side=PICK.selection43(df,51.9)
    assert len(side)==24 and side[side.name.isin(df[raw].name)].eligible.all()
    named,none,_=PICK.select43(side)
    assert set(named)==set(SPEC) and all(n.endswith('+dv') for n in named.values())
    side.loc[side.name.str.endswith('+dv'),'eligible']=False
    named,none,_=PICK.select43(side)
    assert named=={} and set(none)==set(SPEC)

