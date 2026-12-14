"""Independent B synthetic rankings, contrasts, fee limits and hindsight bounds."""
from pathlib import Path
import sys,math,copy
import pytest
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from revision_counter_check import derive
from revision_counter_check_rank import ranking,contrasts
from revision_counter_check_money import best_open,costs
from revision_market_check_fixtures import books,ref
from revision_market_check import derive as A


@pytest.fixture(scope='module')
def inputs():
    b=books();return b,A(b)


@pytest.fixture(scope='module')
def outputs(inputs):
    b,a=inputs;return derive(a['D'],a['T'],a['F'],{i:v['positions'] for i,v in b.items()},ref())


def test_all_six_tables(outputs):
    assert {k:len(v) for k,v in outputs.items()}==dict(U=110,S=36,V=189,W=12,C=96,O=110)
    assert all(v=='available' for v in outputs['V'].attrs['pairs'].values())


def rank_input(n,k):
    dates=pd.date_range('2015-01-01',periods=n)
    return pd.DataFrame([dict(i=0,t='A',entry=d.isoformat(),exit=None,net=1.,w5=int(j<k)) for j,d in enumerate(dates)],columns=['i','t','entry','exit','net','w5'])


@pytest.mark.parametrize('n,k',((0,0),(1,1),(10,1),(30,2),(50,2),(70,4)))
def test_half_even_at_rank_boundary_and_ties(n,k):
    u,s,_=ranking(rank_input(n,k));row=s[(s.i==0)&(s.p==5)].iloc[0];assert row.removed==k
    assert list(u.entry)==sorted(u.entry) and row.open==n and row.open_removed==k


def test_missing_official_top5_refuses():
    with pytest.raises(ValueError):ranking(rank_input(30,1))


def test_concentration_negative_mass_has_null_share():
    t=rank_input(3,1);t['net']=[0.,-1.,-2.];_,s,_=ranking(t);row=s[(s.i==0)&(s.p==5)].iloc[0]
    assert pd.isna(row.share) and row.top==0 and row.k==-3


def test_pair_split_day_routes_and_exclusive_removals(outputs):
    v=outputs['V'];q=v[(v.a==10)&(v.b==11)];assert q.groupby('p').size().eq(8).all()
    assert {'entry_day_day','entry_day_night','entry_night_day','entry_night_night'}<=set(q.kind)
    assert q.loc[q.kind=='entry_day_day','n'].sum()>0 and q.loc[q.kind=='entry_day_night','n'].sum()>0
    assert set(outputs['W'].state)=={'blocked','none','other'} and outputs['W'].groupby(['a','b']).size().eq(6).all()


def test_unavailable_ref_suppresses_pair_numbers(inputs):
    b,a=inputs;flags=ref();flags['125:S5']=False;out=derive(a['D'],a['T'],a['F'],{i:v['positions'] for i,v in b.items()},flags)
    assert out['V'].attrs['pairs']['4/0']=='unavailable' and not((out['V'].a==4)&(out['V'].b==0)).any()


def test_zero_turnover_and_negative_limit():
    d=pd.DataFrame([dict(i=0,d='2015-01-01',t='A',net=0.,fee=.001,rf=.01,u=2.,xs=-.01)])
    c=costs(d);assert c.loc[(c.i==0)&(c.period=='R'),'limit'].iloc[0]==(-.01+.001)/2
    assert c.loc[c.i==1,'limit'].isna().all()


def raw(prices=(100.,110.,105.),close=(100.,100.,999.),div=(0.,0.,0.)):
    return pd.DataFrame(dict(vremya=pd.to_datetime(['2015-01-05 18:20','2015-01-06 10:00','2015-01-06 10:10']),open=prices,close=close,div=div,position=[1.,1.,0.]))


def test_first_open_is_best_and_exit_close_unused():
    r=raw();last=math.log(1.05)-.001;value=best_open(r,r.vremya.iloc[0],r.vremya.iloc[-1],last)
    assert value['n']==2 and value['at']=='2015-01-06T10:00:00' and value['gain']>0
    r.loc[2,'close']=1e300;assert best_open(r,r.vremya.iloc[0],r.vremya.iloc[-1],last)==value


def test_equal_maximum_first_and_dividend_exit():
    r=raw((100.,100.,100.),(100.,100.,100.),(0.,0.,.001));last=(-.0005+.87*.001)-.0005;value=best_open(r,r.vremya.iloc[0],r.vremya.iloc[-1],last)
    assert value['last']==last and value['at']=='2015-01-06T10:10:00'
    r['div']=0.;value=best_open(r,r.vremya.iloc[0],r.vremya.iloc[-1],-.001);assert value['at']=='2015-01-06T10:00:00' and value['gain']==0


def test_prices_after_exit_never_used():
    r=raw();last=math.log(1.05)-.001;before=best_open(r,r.vremya.iloc[0],r.vremya.iloc[-1],last)
    row=dict(vremya=pd.Timestamp('2015-01-07'),open='garbage',close='garbage',div='garbage',position=0.);changed=pd.concat([r,pd.DataFrame([row])],ignore_index=True)
    assert best_open(changed,r.vremya.iloc[0],r.vremya.iloc[-1],last)==before


def test_last_sign_mismatch_blocks_even_within_tolerance():
    r=raw((100.,100.,100.),(100.,100.,100.));r.loc[2,'div']=.001/.87
    canonical=(-.0005+(.87*float(r['div'].iloc[2])))-.0005
    wrong=-1e-16 if canonical>=0 else 1e-16
    with pytest.raises(ValueError,match='sign mismatch'):best_open(r,r.vremya.iloc[0],r.vremya.iloc[-1],wrong)


def test_open_trades_only_shift_and_no_new_paths(outputs):
    o=outputs['O'];opened=o[o.n.isna()];assert len(opened)>0 and opened['shift'].notna().all() and opened[['at','best','last','gain']].isna().all().all()
    assert o.gain.dropna().ge(0).all()


def test_empty_books_have_zero_groups_and_null_bounds(inputs):
    from revision_market_check_core import D
    from revision_market_check_paths import T
    from revision_market_check_signals import F
    d=pd.DataFrame(columns=D);t=pd.DataFrame(columns=T);f=pd.DataFrame(columns=F);positions={i:pd.DataFrame(columns=['ticker','vremya','open','close','position','div']) for i in range(12)}
    out=derive(d,t,f,positions,ref());assert out['U'].empty and out['O'].empty and len(out['S'])==36 and out['S'].removed.eq(0).all()
    assert out['V'].n.eq(0).all() and out['C']['limit'].isna().all()


def test_B_publication_roundtrip(outputs,tmp_path):
    from revision_counter_check_io import publish,load
    out=tmp_path/'b';m=publish(out,lambda:outputs,dict(role='independent',stage='B',market_A_bytes=12345));loaded=load(out)
    assert m['combined_bytes']==m['total_bytes']+12345 and m['pairs']==outputs['V'].attrs['pairs']
    for key in outputs:pd.testing.assert_frame_equal(outputs[key],loaded[key])


def synthetic_source(tmp_path):
    from revision_market_check02_fixtures import books
    from revision_market_check02_run import run as A_run
    from revision_market_check_reader_fixtures import build
    from revision_market_check_io import digest,write,canonical
    root=tmp_path/'source';root.mkdir();b=books();pinned=build(root,b);a=tmp_path/'A';A_run(root,a,pinned=pinned);m=digest((a/'manifest.json').read_bytes());compare=tmp_path/'compare.json';write(compare,(canonical(dict(status='PASS',author_sha256='f'*64,check_sha256=m))+'\n').encode())
    return root,pinned,a,m,compare,digest(compare.read_bytes())


def test_generated_B_reader_units_and_input_bindings(tmp_path):
    import json
    from revision_counter_check_run import run
    from revision_counter_check_rank import PAIRS
    source,pinned,a,sha,compare,compare_sha=synthetic_source(tmp_path);out=tmp_path/'B';m=run(source,out,a,sha,compare,compare_sha,pinned=pinned)
    events=[json.loads(s) for s in (out/'journal.jsonl').read_text().splitlines()]
    for unit in ('run','meta124','meta125','meta126','meta128',*[f'B{b}/{i}' for b in (1,2,3) for i in range(12)],*[f'pair/{a}/{b}' for a,b in PAIRS]):assert [r['status'] for r in events if r['unit']==unit]==['START','SUCCESS']
    assert m['inputs']['market_A_manifest']==sha and m['inputs']['market_A_compare']==compare_sha
    assert len(m['inputs'])==48 and m['combined_bytes']==m['total_bytes']+m['metadata']['market_A_bytes']


@pytest.mark.parametrize('which',('A_manifest','A_compare','positions','D_table'))
def test_B_source_SHA_refusal(tmp_path,which):
    from revision_counter_check_run import run
    source,pinned,a,sha,compare,compare_sha=synthetic_source(tmp_path)
    p=a/'manifest.json' if which=='A_manifest' else compare if which=='A_compare' else source/'data/run/diap_c124_independent_01/selected/book0/positions.parquet' if which=='positions' else a/'D.parquet'
    p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(ValueError):run(source,tmp_path/'broken',a,sha,compare,compare_sha,pinned=pinned)


def test_live_B_denied_before_IO(tmp_path):
    from revision_counter_check_run import run
    with pytest.raises(PermissionError):run(tmp_path,tmp_path/'absent',tmp_path/'A','0'*64,tmp_path/'compare','0'*64)
    assert not(tmp_path/'absent').exists()


def test_unchanged_trade_can_change_removal_after_list_expands():
    base=pd.DataFrame([dict(i=8,t=t,entry=d,exit=None,net=v,w5=int(t=='A')) for t,d,v in (('A','2015-01-01T18:20:00',5.),('B','2015-01-02T18:20:00',4.),('C','2015-01-03T18:20:00',3.))])
    altered=base.copy();altered['i']=9;altered['w5']=0;altered=pd.concat([altered,pd.DataFrame([dict(i=9,t='D',entry='2015-01-04T18:20:00',exit=None,net=6.,w5=1)])],ignore_index=True)
    u,s,maps=ranking(pd.concat([base,altered],ignore_index=True));key=('A','2015-01-01T18:20:00')
    assert maps[8][key]['top5']==1 and maps[9][key]['top5']==0


def test_changed_exit_blocked_and_profitable_hindsight(outputs):
    assert outputs['V'].loc[outputs['V'].kind=='exit','n'].sum()>0
    assert outputs['W'].loc[outputs['W'].state=='blocked','n'].sum()>0
    r=raw((100.,110.,95.),(100.,100.,1.));last=math.log(.95)-.001;value=best_open(r,r.vremya.iloc[0],r.vremya.iloc[-1],last)
    assert value['best']>0 and value['last']<0
