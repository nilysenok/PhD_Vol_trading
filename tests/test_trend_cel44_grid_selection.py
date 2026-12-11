"""Card44 graph and original17 admission known answers, no market."""
from dataclasses import fields
import numpy as np
import pandas as pd
import pytest
from adapter44 import module

G = module('cel_grid44')
SEL = module('cel_select44')
FLOOR = 51.882352941176464
CONTROL = 'S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'


def rows():
    out = []
    for i, p in enumerate(G.krug44(), 1):
        out.append(dict(num=i, name=p.name, fam=p.fam, sharpe=1., sharpe_h1=1.,
                        sharpe_h2=1., sharpe_next=1., admitted=True,
                        wr_t=60., wr=FLOOR, ret_k=20., lag_sharpe=0.,
                        lag_dd=0., mera_k=0., K_k=0.))
    return pd.DataFrame(out)


def test_exact_grid24_and_dv_only_identifiers():
    points = G.krug44()
    assert len(points) == len({p.name for p in points}) == 24
    assert sum(p.name.endswith('+dv') for p in points) == 12
    assert sum(not p.name.endswith('+dv') for p in points) == 12
    assert G.CONTROL == CONTROL
    assert 'wpa504p50' in G.BASE.name
    assert G.BASE.name == CONTROL
    assert G.S4X != CONTROL
    expected = {'G44A': ('rank', (4, 5), (63, 126)),
                'G44B': ('giveback', (2, 4), (50, 75)),
                'G44C': ('tail', (63, 126), (50, 75))}
    assert G.SPECS == expected


@pytest.mark.parametrize('fam', ['G44A', 'G44B', 'G44C'])
def test_rectangular_graph_exact_no_diagonals(fam):
    kind, xs, ys = G.SPECS[fam]
    for x in xs:
        for y in ys:
            p = G.make44(fam, x, y)
            assert G.parse_name(p.name) == (kind, x, y, '+dv')
            for suffix in ('+dv', '', '+exd'):
                name = p.name[:-3] + suffix
                expected = {G.make44(fam, u, v).name[:-3]+suffix
                            for u in xs for v in ys if (u != x)+(v != y) == 1}
                assert set(G.neighbours_names(name)) == expected
                assert len(expected) == 2


@pytest.mark.parametrize('fam, x, y', [('bad',4,63), ('G44A',3,63),
    ('G44A',True,63), ('G44A',4,63.), ('G44B',2,74), ('G44C',62,50)])
def test_strict_constructor_no_coercion(fam,x,y):
    with pytest.raises((ValueError,TypeError,KeyError)):
        G.make44(fam,x,y)


@pytest.mark.parametrize('bad_suffix', ['+DV','+raw','+dv+dv','+dv_extra'])
def test_parser_does_not_accept_fuzzy_suffix(bad_suffix):
    with pytest.raises((ValueError,TypeError,KeyError)):
        G.parse_name(G.dv_points()[0].name[:-3]+bad_suffix)


def test_names_and_fixed_shadow_parameters():
    for p in G.dv_points():
        kind,x,y,suffix = G.parse_name(p.name)
        assert 'ch126a63wpa504p50' in p.name
        assert p.wp_win == 504 and p.wp_level_pct == 50
        if kind == 'rank':
            assert '+rm'+str(y)+'+' in p.name
            assert 'top'+str(x)+'wS50' in p.name
            assert 'ch126a126' not in p.name
        else:
            assert 'top3wS50' in p.name
    one = G.all_by_name44()
    one.pop(G.dv_points()[0].name)
    assert G.dv_points()[0].name in G.all_by_name44()


def test_old_floor_not_new_C02_floor_or_active_share():
    df = rows()
    out = SEL.selection44(df, FLOOR)
    assert out.eligible.all()  # at exactly old floor, below C02 comparison52.5706
    assert np.array_equal(out.wr_orig, df.wr)
    assert np.all(out.control_wr_orig == FLOOR)
    df.loc[0,'wr'] = FLOOR-1e-8
    df.loc[0,'wr_t'] = 100.
    assert not SEL.selection44(df,FLOOR).iloc[0].eligible


@pytest.mark.parametrize('column,value', [('sharpe',.919999),
    ('sharpe_h1',.919999), ('sharpe_h2',.919999),
    ('ret_k',14.79999), ('admitted',False)])
def test_each_strict_admission_constraint(column,value):
    df = rows()
    df.loc[0,column] = value
    assert not SEL.selection44(df,FLOOR).iloc[0].eligible
    assert SEL.selection44(df,FLOOR).iloc[1:].eligible.all()


def test_equal_threshold_is_admitted():
    df=rows()
    df.loc[:,['sharpe','sharpe_h1','sharpe_h2']] = .92
    df.loc[:,'ret_k'] = 14.8
    assert SEL.selection44(df,FLOOR).eligible.all()


@pytest.mark.parametrize('column',['sharpe','sharpe_h1','sharpe_h2','ret_k','wr'])
@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_metric_cannot_silently_be_admitted(column,bad):
    df=rows();df.loc[0,column]=bad
    try:
        out=SEL.selection44(df,FLOOR)
    except (ValueError,TypeError):
        return
    assert not out.iloc[0].eligible


def test_K_has_self_and_two_edges_not_diagonal_or_raw_peer():
    df=rows()
    names=G.family_nodes('G44A')
    for n,value in zip(names,[.1,.2,.3,.4]):
        df.loc[df.name==n,'lag_dd']=value
    out=SEL.selection44(df,FLOOR).set_index('name')
    assert out.loc[names[0],'K_orig_k'] == pytest.approx(.2)
    for n in names:
        expected=sum(out.loc[k,'mera_orig_k'] for k in [n]+G.neighbours_names(n))/3
        assert out.loc[n,'K_orig_k'] == pytest.approx(expected)


def test_raw_better_K_cannot_be_chosen():
    df=rows()
    raw=~df.name.str.endswith('+dv')
    df.loc[raw,'wr']=100.
    selected=SEL.selection44(df,FLOOR)
    named,none,dropped=SEL.select44(selected)
    assert set(named)==set(G.SPECS)
    assert all(n.endswith('+dv') for n in named.values())
    assert none=={} and dropped==[]


def test_ineligible_dv_never_replaced_by_eligible_raw():
    df=rows()
    df.loc[df.name.str.endswith('+dv'),'sharpe_h1']=.5
    named,none,dropped=SEL.select44(SEL.selection44(df,FLOOR))
    assert named=={} and set(none)==set(G.SPECS)


def test_nearduplicate_falls_to_next_then_exhaustion(monkeypatch):
    selection=SEL.selection44(rows(),FLOOR)
    initial,_,_=SEL.select44(selection)
    bad=set(initial.values())
    def overlap(a,b):return (.99,.99) if a in bad else (.98,.999)
    monkeypatch.setattr(SEL.DOC14,'overlap',overlap)
    named,none,dropped=SEL.select44(selection,opened=('old',),path_of=lambda n:n)
    assert set(named)==set(G.SPECS) and none=={}
    assert not(set(named.values())&bad) and {x[0] for x in dropped}==bad
    monkeypatch.setattr(SEL.DOC14,'overlap',lambda a,b:(.999,1.))
    named,none,dropped=SEL.select44(selection,opened=('old',),path_of=lambda n:n)
    assert named=={} and set(none)==set(G.SPECS) and len(dropped)==12


def test_near_K_tie_uses_development_Sharpe_not_raw_or_low_num():
    selection=SEL.selection44(rows(),FLOOR)
    names=G.family_nodes('G44A')
    selection.loc[selection.name.isin(names),'K_orig_k']=[.10,.104,.2,.3]
    selection.loc[selection.name==names[0],'sharpe']=1.
    selection.loc[selection.name==names[1],'sharpe']=1.2
    assert SEL.select44(selection)[0]['G44A']==names[1]


def test_test_catches_wrong_old_floor_mutation(monkeypatch):
    original=SEL.selection44
    monkeypatch.setattr(SEL,'selection44',lambda df,floor:original(df,52.57058823529412))
    with pytest.raises(AssertionError):
        test_old_floor_not_new_C02_floor_or_active_share()
