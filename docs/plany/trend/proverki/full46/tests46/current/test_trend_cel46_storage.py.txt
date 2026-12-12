"""Append-only artifacts and honest attempts; synthetic data, real guards."""
import hashlib,json
from datetime import datetime,timedelta
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from fixtures46 import market17
from adapter46 import module


@pytest.fixture
def G():return module('cel_grid46')
@pytest.fixture
def C():return module('cel_cmd46')
@pytest.fixture
def RUN():return module('cel_run46')


def rows46(G,RUN,monkeypatch):
    # Existing purely synthetic old-grid helper, not a financial loader.
    from test_trend_cel45_storage import rows45
    R9=module('cel_run9');old,df44=rows45(module('cel_grid45'),module('cel_run45'),monkeypatch)
    previous=pd.concat([old,df44],ignore_index=True);template=previous.iloc[-1].to_dict()
    values=[]
    for i,p in enumerate(G.krug46(),len(previous)+1):
        values.append({**template,'num':i,'name':p.name,'fam':p.fam,'base':p.base,
            'krug':46,'strat':p.strat,'tf':p.tf_label,'params':p.params,'sides':'L',
            'filt':p.filt,'a':p.a,'b':p.b,'wts':p.wts,'ret':20.,'ret_k':20.,
            'mera':0.,'mera_t':0.,'mera_k':0.,'K_k':0.})
    frame=RUN.add_k46(pd.DataFrame(values),previous)
    return previous,R9.add_kal9(frame,previous)


def test_atomic_append24_exact_prefix_repeat_and_stale_refused(G,C,RUN,tmp_path,monkeypatch):
    R9=module('cel_run9');previous,frame=rows46(G,RUN,monkeypatch);path=tmp_path/'registry.csv'
    previous[R9.COLS9].to_csv(path,index=False);before=path.read_bytes()
    C.append46(frame,path,before);after=path.read_bytes()
    assert after.startswith(before)
    got=pd.read_csv(path);assert len(got)==len(previous)+24
    assert got.name.iloc[-24:].tolist()==[p.name for p in G.krug46()]
    for snapshot in (before,after):
        with pytest.raises(ValueError):C.append46(frame,path,snapshot)
        assert path.read_bytes()==after


@pytest.mark.parametrize('column,value',[('name','duplicate_bad'),('num',99999),
    ('fam','G46Z'),('ret_k',np.nan),('K_k',99.),('krug',45),('admitted',False)])
def test_malformed_last_row_never_partially_writes(G,C,RUN,tmp_path,monkeypatch,column,value):
    R9=module('cel_run9');previous,frame=rows46(G,RUN,monkeypatch);path=tmp_path/'registry.csv'
    previous[R9.COLS9].to_csv(path,index=False);before=path.read_bytes()
    frame.loc[frame.index[-1],column]=value
    with pytest.raises((ValueError,SystemExit,KeyError)):C.append46(frame,path,before)
    assert path.read_bytes()==before


def context(RUN,tmp,run_id):
    mk=market17(220)
    svod=pd.DataFrame({'ticker':['AFLT'],'record':pd.to_datetime(['2017-05-01']),
        'dps':[1.],'announce':pd.to_datetime([None]),'godna':[1],'godna_korr':[1]})
    bundle=SimpleNamespace(mode='razrabotka',mk=mk,svod=svod,market=lambda kind:mk)
    return bundle,mk.rate,RUN.development_ledger46(bundle,mk.rate,tmp/'attempts.jsonl',run_id)


def records(path):return [json.loads(line) for line in path.read_text().splitlines()]


def test_ledger46_has_own_names_UTC_append_and_distinct_union(G,RUN,tmp_path):
    bundle,rate,ledger=context(RUN,tmp_path,'known46');names=[p.name for p in G.krug46()]
    ledger.started(names[0]);prefix=ledger.path.read_bytes()
    ledger.completed(names[0]);ledger.started(names[12]);ledger.blocked_unit(names[12],'known synthetic cash unit fault')
    assert ledger.path.read_bytes().startswith(prefix)
    rows=records(ledger.path)
    assert [r['status'] for r in rows]==['started','completed','started','blocked_unit']
    required={'time_utc','run_id','point_name','mode','sourceSHA','inputSHA','status','reason'}
    for r in rows:
        assert required<=set(r) and r['run_id']=='known46'
        assert r['mode']=='razrabotka_full17_close_next'
        assert datetime.fromisoformat(r['time_utc'].replace('Z','+00:00')).utcoffset()==timedelta(0)
        assert r['sourceSHA']==hashlib.sha256(ledger.source.read_bytes()).hexdigest()
        assert r['inputSHA']==hashlib.sha256(ledger.inputs.read_bytes()).hexdigest()
    assert RUN.attempted_names46(ledger.path)=={names[0],names[12]}
    assert RUN.attempt_count46(ledger.path)==2
    assert RUN.attempt_count46(ledger.path,registry_names=[names[0],names[1],names[12]])==3
    old=module('cel_grid44').krug44()[0].name
    with pytest.raises(ValueError):ledger.started(old)
    assert RUN.attempt_count46(ledger.path)==2


def test_whole_run_cash_STOP_records_started_and_blocked_only(G,RUN,tmp_path,monkeypatch):
    U=module('cel_unit44');bundle,rate,ledger=context(RUN,tmp_path,'blocked46')
    first=G.krug46()[0].name;calls=[]
    def producer(bundle,p):
        if p.name==G.CONTROL:return object(),object()
        assert records(ledger.path)[-1]['status']=='started'
        assert records(ledger.path)[-1]['point_name']==p.name
        calls.append(p.name);raise U.UnitPricingError('known synthetic unpriceable leg')
    monkeypatch.setattr(RUN.R13,'wides13',producer)
    with pytest.raises(U.UnitPricingError):
        RUN.run_krug46(bundle,rate,pd.DataFrame(),51.882352941176464,log=lambda *a:None,ledger=ledger)
    assert calls==[first]
    assert [r['status'] for r in records(ledger.path)]==['started','blocked_unit']
    assert RUN.attempted_names46(ledger.path)=={first}
    assert all(p.name not in RUN.attempted_names46(ledger.path) for p in G.krug46()[1:])


def test_missing_context_refuses_before_new_full17(RUN,monkeypatch):
    calls=[]
    def forbidden(*a,**kw):calls.append(True);raise AssertionError('model reached without frozen context')
    monkeypatch.setattr(RUN.R13,'wides13',forbidden)
    with pytest.raises((ValueError,RuntimeError,PermissionError)):
        RUN.run_krug46(object(),None,pd.DataFrame(),51.882352941176464,ledger=None)
    assert calls==[]


@pytest.mark.parametrize('field',['idx','own','cal','fown','fmkt'])
def test_effective_input_mutation_after_hash_is_refused(RUN,tmp_path,field):
    bundle,rate,ledger=context(RUN,tmp_path,'mutated46');mk=bundle.mk
    if field=='idx':mk.ref['idx'][1][-1]+=1
    elif field=='own':mk.ref['own']['AFLT'][1][-1]+=1
    elif field=='cal':mk.cal['H4']=mk.cal['H4'][:-1]
    else:getattr(mk.bars['H4']['AFLT'],field)[-1]=0
    with pytest.raises(ValueError):ledger.assert_inputs(bundle,rate)
    assert RUN.attempt_count46(ledger.path)==0


def fake_financial_context(RUN,bundle,monkeypatch):
    # Protocol fixture: real input/ledger guards, no strategy or price loader.
    monkeypatch.setattr(RUN.M,'rows_of',lambda *a,**kw:np.ones(2,bool))
    monkeypatch.setattr(RUN.PICK,'orig_share',lambda *a:53.)
    monkeypatch.setattr(RUN.R6,'eval6',lambda *a,**kw:{'sharpe':1.})
    monkeypatch.setattr(RUN.R4,'port_dd',lambda *a:0.)
    monkeypatch.setattr(RUN.R24,'market_of',lambda *a:(bundle.mk,{}))
    monkeypatch.setattr(RUN.M,'ticker_rows',lambda *a:pd.DataFrame(
        {'ticker':list(bundle.mk.bars['D']),'win_rate':np.full(17,53.)}))
    monkeypatch.setattr(RUN.R32,'point_stats32',lambda *a:{})
    monkeypatch.setattr(RUN.S,'diagnostics',lambda *a:{})
    finished=[]
    def stats(mk,point,cache):finished.append(point.name);return {}
    monkeypatch.setattr(RUN.S,'bar_weight_stats',stats)
    def wide():
        z=np.zeros((2,17))
        return SimpleNamespace(P=z.copy(),G=z.copy(),C=z.copy(),
                               M=np.ones((2,17),bool),scale=1.)
    return finished,wide


@pytest.mark.parametrize('failure',['sink_error','sink_unit','post_sink_input'])
def test_same_pass_sink_exact_objects_once_before_completed_or_STOP(G,RUN,tmp_path,monkeypatch,failure):
    U=module('cel_unit44');bundle,rate,ledger=context(RUN,tmp_path,'sink46')
    finished,wide=fake_financial_context(RUN,bundle,monkeypatch)
    names=[p.name for p in G.krug46()];produced={};calls=[];sunk=[]
    class SinkFailure(RuntimeError):pass
    def producer(bundle,p):
        calls.append(p.name)
        assert p.name not in produced,'same-pass model recalculated'
        produced[p.name]=(wide(),wide())
        return produced[p.name]
    def sink(p,wc,wn):
        assert p.name in finished,'sink called before row/stat calculation'
        assert wc is produced[p.name][0] and wn is produced[p.name][1]
        assert records(ledger.path)[-1]['status']=='started'
        assert records(ledger.path)[-1]['point_name']==p.name
        assert p.name not in sunk,'sink repeated'
        sunk.append(p.name)
        if p.name==names[2]:
            if failure=='sink_error':raise SinkFailure('known synthetic sink fault')
            if failure=='sink_unit':raise U.UnitPricingError('known synthetic sink unit fault')
            bundle.mk.ref['idx'][1][-1]+=1
    monkeypatch.setattr(RUN.R13,'wides13',producer)
    expected=SinkFailure if failure=='sink_error' else U.UnitPricingError if failure=='sink_unit' else ValueError
    results=[]
    with pytest.raises(expected):
        results.append(RUN.run_krug46(bundle,rate,pd.DataFrame(),51.882352941176464,
            log=lambda *a:None,ledger=ledger,series_sink=sink))
    assert results==[],'caller obtained a partial registry result'
    assert calls==[G.CONTROL]+names[:3] and sunk==names[:3]
    rows=records(ledger.path)
    assert [r['point_name'] for r in rows if r['status']=='completed']==names[:2]
    assert [r['point_name'] for r in rows if r['status']=='started']==names[:3]
    assert [r['point_name'] for r in rows if r['status']=='blocked_unit']==(
        [names[2]] if failure=='sink_unit' else [])
    assert RUN.attempted_names46(ledger.path)==set(names[:3])
