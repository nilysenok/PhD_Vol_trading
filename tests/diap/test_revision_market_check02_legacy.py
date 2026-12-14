"""Synthetic-only independent A witnesses and strict publication regressions."""
from pathlib import Path
import sys,math,copy
import pandas as pd
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from revision_market_check02 import derive
from revision_market_check02_fixtures import books,TICKERS,DATES
from revision_market_check_core import bars
from revision_market_check_paths import trace
from revision_market_check_pairs import overlaps,stats
from revision_market_check_labels import drawdowns
from revision_market_check_io import publish,load


@pytest.fixture(scope='module')
def inputs():return books()


@pytest.fixture(scope='module')
def outputs(inputs):return derive(inputs)


def test_generated_inventory(outputs):
    assert {k:len(v) for k,v in outputs.items()}==dict(D=1836,T=110,F=176,H=241,J=204,L=299,P=1782,R=153)
    assert outputs['D'].i.nunique()==12 and outputs['D'].t.nunique()==17


def test_stored_day_net_is_authoritative(inputs,outputs):
    for i,book in inputs.items():
        expected={(r.ticker,pd.Timestamp(r.den).strftime('%Y-%m-%d')):r.net for r in book['dni'].itertuples()}
        for r in outputs['D'].loc[outputs['D'].i==i].itertuples():assert r.net==expected.get((r.t,r.d),0.)


def test_carry_on_absent_day_has_zero_finance(outputs):
    d=outputs['D'];r=d.loc[(d.i==0)&(d.t=='ALRS')&(d.d=='2015-01-06')].iloc[0]
    assert r.carry==1 and r.present==0 and r['exp']==0 and r.net==r.rf==r['xs']==0


def test_full_daily_rate_on_first_open_exit(outputs):
    d=outputs['D'];r=d.loc[(d.i==0)&(d.t=='AFLT')&(d.d=='2015-01-07')].iloc[0]
    assert r['exp']==1 and r.rf==.07/365 and r.sell==1


def test_blocked_signal_wait_observed_fill_null(outputs):
    f=outputs['F'];q=f[f.reason=='blocked'];assert len(q)>0 and q.wait.notna().all() and q['fill'].isna().all() and q.status.eq('none').all()


@pytest.mark.parametrize('status,opportunity',(('div','available'),('expired','expired'),('pending','pending')))
def test_order_status_vs_opportunity(outputs,status,opportunity):
    f=outputs['F'];q=f[f.status==status];assert len(q)==12 and q.opportunity.eq(opportunity).all() and q['fill'].isna().all()
    assert q.wait.notna().all() if status=='div' else q.wait.isna().all()


def test_closed_and_open_trade_marks(outputs):
    t=outputs['T'];assert t.exit.isna().any() and t.exit.notna().any()
    assert t.loc[t.exit.isna(),'evening'].notna().all() and t.nights.ge(0).all() and t.width.ge(1).all()


def test_dividend_exit_and_ordered_equal_marks():
    raw=pd.DataFrame(dict(vremya=pd.to_datetime(['2015-01-05 18:20','2015-01-06 10:00']),bar=[0,1],open=100.,close=100.,high=100.,low=100.,div=[0.,.001],position=[1.,0.]))
    bb=bars(raw);net=(-.0005+.87*.001)-.0005;r=trace(bb,net)
    assert r['lo']==-.0005 and r['lo_at']=='0/post' and r['hi_at']=='1/pre'
    assert r['first']==-.0005+.87*.001 and r['nights']==1 and r['evening']==-.0005 and r['bars']==1
    assert r['hc']==0 and r['one']==-.0005 and r['three'] is None


def test_missing_hl_only_full_excursions_unavailable(inputs):
    changed=copy.deepcopy(inputs)
    for b in changed.values():b['positions']=b['positions'].drop(columns=['high','low'])
    out=derive(changed);assert out['T'][['lo','hi','lo_at','hi_at']].isna().all().all() and out['R'].liq.isna().all()
    assert out['T'].lc.notna().all() and out['R'].vol.notna().any()


def test_signed_drawdown_no_initial_zero_and_recovery():
    rows=[]
    for t,values in (('A',[-1.,2.,-3.,3.]),('B',[0.,0.,0.,0.]),('C',[-1.,2.,-3.,3.])):
        for d,v in zip(pd.date_range('2015-01-01',periods=4),values):rows.append(dict(i=0,t=t,d=d.strftime('%Y-%m-%d'),net=v))
    j=drawdowns(pd.DataFrame(rows)).set_index('t');assert j.loc['A','dd']==-3 and j.loc['A','peak']=='2015-01-02' and j.loc['A','bottom']=='2015-01-03' and j.loc['A','recovery']=='2015-01-04'
    assert j.loc['B','dd']==0 and j.loc['B','peak'] is None


def test_overlap_excludes_touch_and_weekends():
    t=pd.DataFrame([dict(i=0,entry='2015-01-02T18:00:00',exit='2015-01-05T10:00:00'),dict(i=1,entry='2015-01-05T10:00:00',exit='2015-01-05T11:00:00'),dict(i=2,entry='2015-01-02T19:00:00',exit='2015-01-05T11:00:00')])
    l=overlaps(t,pd.to_datetime(['2015-01-02','2015-01-05']));assert not ((l.i==0)&(l.j==1)).any()
    assert set(l.d)=={'2015-01-02','2015-01-05'} and not l.d.eq('2015-01-03').any()


def test_constant_and_short_correlations():
    assert stats([1.],[2.])==(1,None,None,0)
    n,cov,corr,loss=stats([1.,1.],[2.,3.]);assert n==2 and cov==0 and corr is None and loss==0
    assert stats([-1.,1.],[-2.,2.])[2]==1.


@pytest.mark.parametrize('which',('price','scale','duplicate','position','rate','dni','trade','source','fee','w5'))
def test_input_corruption_refused(inputs,which):
    value=copy.deepcopy(inputs);b=value[0]
    if which=='price':b['positions'].loc[0,'open']=0
    elif which=='scale':value[1]['positions'].loc[0,'open']*=2
    elif which=='duplicate':b['positions']=pd.concat([b['positions'],b['positions'].iloc[:1]],ignore_index=True)
    elif which=='position':b['positions'].loc[0,'position']=.5
    elif which=='rate':value[1]['rate'].loc[0,'rate']+=.01
    elif which=='dni':b['dni'].loc[b['dni'].den==DATES[0],'net']+=.01
    elif which=='trade':b['trades'].loc[0,'rezultat']+=.01
    elif which=='source':b['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='fee':b['ledger'].loc[0,'fee']+=.001
    else:b['best5_selected'].loc[0,'vhod']+=pd.Timedelta(minutes=1)
    with pytest.raises((ValueError,AssertionError)):derive(value)


def test_publication_roundtrip_sha_and_no_overwrite(outputs,tmp_path):
    out=tmp_path/'new';manifest=publish(out,lambda:outputs,dict(role='independent',synthetic=True))
    loaded=load(out)
    for key in outputs:pd.testing.assert_frame_equal(outputs[key],loaded[key])
    assert manifest['total_bytes']==sum(p.stat().st_size for p in out.iterdir())
    with pytest.raises(FileExistsError):publish(out,lambda:outputs,{})
    p=out/'D.parquet';p.write_bytes(p.read_bytes()+b'x')
    with pytest.raises(ValueError):load(out)


def test_capacity_error_preserves_journal(outputs,tmp_path,monkeypatch):
    import revision_market_check_io as io
    from collections import namedtuple
    Space=namedtuple('Space','total used free');monkeypatch.setattr(io.shutil,'disk_usage',lambda _:Space(1,1,0));out=tmp_path/'full'
    with pytest.raises(ValueError):publish(out,lambda:outputs,{})
    assert 'ERROR' in (out/'journal.jsonl').read_text() and not(out/'manifest.json').exists()


def test_R_labels_do_not_see_future(inputs):
    from revision_market_check_core import split_books
    from revision_market_check_labels import labels
    frames,calendar,_=split_books(inputs);before=labels(frames[0],calendar);altered=copy.deepcopy(frames[0])
    for frame in altered.values():
        mask=frame.vremya>=pd.Timestamp('2021-01-01');frame.loc[mask,['open','high','low','close']]*=2
    after=labels(altered,calendar)
    pd.testing.assert_frame_equal(before[before.d<'2021-01-01'].reset_index(drop=True),after[after.d<'2021-01-01'].reset_index(drop=True))


def test_R_and_J_discrete_schemas(outputs):
    r=outputs['R'];assert all(str(r[k].dtype)=='Int64' for k in ('regime','vol','liq'))
    assert r.groupby('d').regime.nunique().max()==1 and set(r.regime.dropna())<=set((-1,0,1))
    j=outputs['J'];assert j.dd.le(0).all() and np.allclose(j.dd,j.sync+j.other,rtol=0,atol=2e-12)


def test_independent_reader_generated_envelopes(inputs,tmp_path):
    from revision_market_check_reader import Reader
    from revision_market_check_reader_fixtures import build
    pinned=build(tmp_path,inputs);journal=[];reader=Reader(tmp_path,lambda status,unit:journal.append((status,unit)),pinned);reader.prepare();loaded={i:reader.book(i) for i in range(12)}
    assert journal==[(s,'meta'+str(n)) for n in (124,125,126,128) for s in ('START','SUCCESS')]
    assert len(reader.inputs)==142 and all(reader.reference().values())
    for i in inputs:
        for key in inputs[i]:pd.testing.assert_frame_equal(inputs[i][key].reset_index(drop=True),loaded[i][key].reset_index(drop=True))
    with pytest.raises(ValueError,match='Repeated book'):reader.book(0)


@pytest.mark.parametrize('which',('evidence','reference','provenance','lifecycle','manifest','table','symlink'))
def test_reader_SHA_path_refuses_corruption(inputs,tmp_path,which):
    from revision_market_check_reader import Reader
    from revision_market_check_reader_fixtures import build
    pinned=build(tmp_path,inputs);root=tmp_path/'data/run/diap_c124_independent_01/selected';mapping={'evidence':tmp_path/'docs/plany/diap/krugi/c124_evidence.json','reference':tmp_path/'docs/plany/diap/krugi/c124_reference.py','provenance':root/'provenance.json','lifecycle':root/'lifecycle.jsonl','manifest':root/'book0/manifest.json','table':root/'book0/positions.parquet','symlink':root/'book0/positions.parquet'};p=mapping[which]
    if which=='symlink':p.rename(p.with_suffix('.copy'));p.symlink_to(p.with_suffix('.copy'))
    else:p.write_bytes(p.read_bytes()+b'changed')
    reader=Reader(tmp_path,lambda *_:None,pinned)
    with pytest.raises(ValueError):reader.prepare();reader.book(0)


def test_ref_unavailable_on_byte_hash_or_pins_difference(inputs,tmp_path):
    from revision_market_check_reader import Reader
    from revision_market_check_reader_fixtures import build
    pinned=build(tmp_path,inputs);r=Reader(tmp_path,lambda *_:None,pinned);r.prepare();r.cached['C125:REF118-S5']['artifacts']['dni']['sha256']='0'*64
    assert not r.reference()['125:S5'] and r.reference()['125:S6']
    r.meta[126]['pins']['author']=('0'*64,'1'*64);assert not r.reference()['126:S5'] and not r.reference()['126:S6']


def test_production_reader_run_generated_units(inputs,tmp_path):
    import json
    from revision_market_check_reader_fixtures import build
    from revision_market_check_reader import IDS
    from revision_market_check02_run import run
    source=tmp_path/'source';source.mkdir();pinned=build(source,inputs);out=tmp_path/'out';m=run(source,out,pinned=pinned);events=[json.loads(s) for s in (out/'journal.jsonl').read_text().splitlines()]
    assert m['role']=='independent' and m['stage']=='A' and m['ids']==list(IDS) and len(m['inputs'])==142
    for unit in ('run','meta124','meta125','meta126','meta128',*IDS):assert [r['status'] for r in events if r['unit']==unit]==['START','SUCCESS']
    assert events[-1]['manifest_sha256'] and all(m['ref'].values());load(out)


def test_live_reader_denied_before_any_IO(tmp_path):
    from revision_market_check02_run import run
    with pytest.raises(PermissionError):run(tmp_path,tmp_path/'never')
    assert not(tmp_path/'never').exists()


def test_reader_failure_not_run_accounting(inputs,tmp_path):
    import json
    from revision_market_check_reader_fixtures import build
    from revision_market_check_reader import IDS
    from revision_market_check02_run import run
    source=tmp_path/'source';source.mkdir();pinned=build(source,inputs);p=source/'data/run/diap_c124_independent_01/selected/book0/positions.parquet';p.write_bytes(p.read_bytes()+b'bad');out=tmp_path/'broken'
    with pytest.raises(ValueError):run(source,out,pinned=pinned)
    events=[json.loads(s) for s in (out/'journal.jsonl').read_text().splitlines()]
    assert [r['status'] for r in events if r['unit']==IDS[0]]==['START','ERROR']
    for unit in IDS[1:]:assert [r['status'] for r in events if r['unit']==unit]==['NOT_RUN']
    assert events[-1]['unit']=='run' and events[-1]['status']=='ERROR' and not(out/'manifest.json').exists()


@pytest.mark.parametrize('which',('fields','tolerance','exact'))
def test_reference_source_contract_required(which):
    from revision_market_check_reader import reference_checks
    source="for key in ('positions','dni','rate','trades','best5_selected','best5_ranking','best5_reduced_days'):\n    pd.testing.assert_frame_equal(a,b,check_exact=key=='positions',rtol=0.,atol=2e-12)\n"
    assert reference_checks(source.encode())
    source=source.replace("'dni',",'') if which=='fields' else source.replace('2e-12','1e-10') if which=='tolerance' else source.replace("key=='positions'",'False')
    assert not reference_checks(source.encode())


@pytest.mark.parametrize('which',('old','future','duplicate','non_midnight','nan_warmup'))
def test_source_rate_validation_before_projection(inputs,which):
    value=copy.deepcopy(inputs);rate=value[0]['rate'];row=rate.iloc[0].copy()
    row['date']=pd.Timestamp('2013-12-31') if which=='old' else pd.Timestamp('2022-01-01') if which=='future' else pd.Timestamp('2014-01-01') if which=='nan_warmup' else rate.date.iloc[0]+pd.Timedelta(hours=1) if which=='non_midnight' else rate.date.iloc[0]
    if which=='nan_warmup':row['rate']=float('nan')
    value[0]['rate']=pd.concat([rate,pd.DataFrame([row])],ignore_index=True)
    with pytest.raises(ValueError):derive(value)


def test_ref_reason_matches_each_unavailable_strategy(inputs,tmp_path):
    from revision_market_check_reader import Reader
    from revision_market_check_reader_fixtures import build
    pinned=build(tmp_path,inputs);r=Reader(tmp_path,lambda *_:None,pinned);r.prepare();r.cached['C125:REF118-S5']['artifacts']['dni']['sha256']='0'*64
    flags=r.reference();assert set(r.ref_reasons)=={k for k,v in flags.items() if not v}=={'125:S5'}
    assert 'dni' in r.ref_reasons['125:S5']


def test_no_second_terminal_after_success_append_error(outputs,tmp_path,monkeypatch):
    import json
    import revision_market_check_io as io
    append=io.append
    def fault(path,value):
        append(path,value)
        if value['status']=='SUCCESS':raise OSError('synthetic late durability failure')
    monkeypatch.setattr(io,'append',fault);out=tmp_path/'late'
    with pytest.raises(OSError):io.publish(out,lambda:outputs,{})
    events=[json.loads(s) for s in (out/'journal.jsonl').read_text().splitlines()]
    assert [r['status'] for r in events]==['START','SUCCESS']
