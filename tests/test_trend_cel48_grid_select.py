"""Card-only descriptor, graph, original17 admission and selection answers."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import oracle48 as O
from runtime_fixtures48 import shortfall
from adapter48 import module,source_frozen


@pytest.fixture
def G():return module('cel_grid48')
@pytest.fixture
def PICK():return module('cel_select48')


def rows(G):
    return pd.DataFrame([dict(num=2650+i,name=p.name,fam=p.fam,sharpe=1.1,
        sharpe_h1=1.,sharpe_h2=1.2,sharpe_next=1.09,admitted=True,
        wr=52.9,wr_t=52.9,ret=20.,ret_k=20.,dd=-15.,lag_sharpe=0.,
        lag_dd=0.,mera_k=0.,K_k=0.) for i,p in enumerate(G.krug48())])


def test_exact_card_grid_order_fields_and_old_descriptors_unchanged(G):
    old=module('cel_grid47');before=old.all_by_name47();snapshot=deepcopy(before)
    expected=O.descriptors();pts=G.krug48()
    assert [p.name for p in pts]==[p[0] for p in expected]
    assert len(pts)==len(set(p.name for p in pts))==24
    assert not set(p.name for p in pts)&set(before)
    assert G.CONTROL==O.C02 and G.S3H==O.S3H
    for p,(name,f,x,y,s) in zip(pts,expected):
        assert p.fam==f+('0' if not s else '')
        assert p.wp_win==504 and p.wp_level_pct==50
        assert p.o('top')==3
        assert not p.q43_kind and not p.q44_kind and not p.q45_kind and not p.q46_kind and not p.q47_kind
    after=G.all_by_name48()
    for n,p in snapshot.items():assert after[n]==p
    assert before==snapshot


def test_all_graphs_have_two_symmetric_single_coordinate_edges(G):
    own=O.descriptors()
    for n,f,x,y,s in own:
        expected={m for m,g,a,b,t in own if g==f and s==t and ((x!=a)+(y!=b)==1)}
        got=G.neighbours_names(n)
        assert len(got)==2 and set(got)==expected
        for m in got:assert n in G.neighbours_names(m)


@pytest.mark.parametrize('fam,x,y',[('G48A',3,0),('G48A',1,2),('G48B',10,4),('G48B',30,3),('G48C',1,10),('G48C',2,30),('G48Z',1,2)])

def test_unknown_descriptor_parameters_rejected_before_io(G,fam,x,y):
    with pytest.raises(ValueError):G.make48(fam,x,y)


def test_secondary_active_comparison_does_not_replace_old_floor(G,PICK):
    df=rows(G);values={n:52. for n in df.name}
    out=PICK.selection48(df,51.882352941176484,values)
    assert out.eligible.all()  # Between oldfloor and C02comparison52.570588.
    values={n:55*16/17 for n in df.name}
    out=PICK.selection48(df,51.882352941176484,values)
    assert not out.eligible.any()  # Active55 cannot rescue inactive0 mean17.


@pytest.mark.parametrize('col,value',[('sharpe',.919),('sharpe_h1',.919),
    ('sharpe_h2',.919),('ret_k',14.799999),('admitted',False)])
def test_each_strict_admission_gate_kept(G,PICK,col,value):
    df=rows(G);df[col]=value
    out=PICK.selection48(df,51.882352941176484,{n:53. for n in df.name})
    assert not out.eligible.any()


@pytest.mark.parametrize('col',['sharpe','sharpe_h1','sharpe_h2','sharpe_next','ret_k','wr_t','mera_k','K_k'])
@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_cannot_be_silently_admitted(G,PICK,col,bad):
    df=rows(G);df.loc[df.index[0],col]=bad
    with pytest.raises(ValueError):PICK.selection48(df,51.882352941176484,{n:53. for n in df.name})


def test_original17_nonfinite_rejected(G,PICK):
    df=rows(G);values={n:53. for n in df.name};values[df.name.iloc[0]]=np.nan
    with pytest.raises(ValueError):PICK.selection48(df,51.882352941176484,values)


def test_measure_and_K_use_own_two_by_two_graph(G,PICK):
    df=rows(G);values={n:49+i%4 for i,n in enumerate(df.name)}
    out=PICK.selection48(df,51.882352941176484,values).set_index('name')
    own=O.descriptors();measures={n:shortfall(1.1,20.,-15.,values[n]) for n in df.name}
    for n,f,x,y,s in own:
        neighbours=[m for m,g,a,b,t in own if f==g and s==t and ((x!=a)+(y!=b)==1)]
        assert out.loc[n,'mera_orig_k']==pytest.approx(measures[n],abs=1e-12)
        assert out.loc[n,'K_orig_k']==pytest.approx(np.mean([measures[n]]+[measures[m] for m in neighbours]),abs=1e-12)


def selection_fixture(G,PICK):
    df=rows(G);out=PICK.selection48(df,51.882352941176484,{n:53. for n in df.name})
    fam=out[(out.fam=='G48A')&out.name.str.endswith('+dv')].name.tolist()
    out.loc[out.fam=='G48A','K_orig_k']=.2
    out.loc[out.name==fam[0],'K_orig_k']=.01
    out.loc[out.name==fam[1],'K_orig_k']=.014
    out.loc[out.name==fam[1],'sharpe']=1.3
    out.loc[out.name.str.endswith('+dv')==False,'sharpe']=9.
    out.loc[out.name.str.endswith('+dv')==False,['sharpe_h1','sharpe_h2','sharpe_next']]=9.
    return out,fam


def test_U6_tolerance_then_Sharpe_and_raw_never_selected(G,PICK):
    out,names=selection_fixture(G,PICK)
    chosen,none,dropped=PICK.select48(out)
    assert chosen['G48A']==names[1]
    assert len(chosen)<=3 and all(n.endswith('+dv') for n in chosen.values())
    assert set(chosen)<=set(O.SPECS)


def test_historical_near_duplicate_uses_reserve_not_raw(G,PICK,monkeypatch):
    out,names=selection_fixture(G,PICK)
    def overlap(a,b):return (.995,.999) if a.name==names[1] else (.8,.999)
    monkeypatch.setattr(PICK.DOC14,'overlap',overlap)
    chosen,none,dropped=PICK.select48(out,opened=['historic'],path_of=lambda n:Path('/tmp')/n)
    assert chosen['G48A']!=names[1] and chosen['G48A'].endswith('+dv')
    assert any(d[0]==names[1] for d in dropped)
