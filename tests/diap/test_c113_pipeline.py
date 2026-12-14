"""Generated C113 teacher/clock/actions and immutable BOTH first-wave proof."""
from pathlib import Path
import sys
import json
from datetime import datetime
import numpy as np
import pandas as pd
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]


def test_own_clock_fixed_jan_july_and_terminal_error(monkeypatch):
    import c113_independent_clock as module
    calls=[]
    def cold(basket,strategy,cutoff):
        calls.append(cutoff);return dict(selected=[],counts={'MISSING':1})
    monkeypatch.setattr(module,'support',cold)
    clock=module.Clock();market={'bary':{}}
    assert clock.get(pd.Timestamp('2022-08-03'),'S5',market,None,None)['status']=='COLD'
    assert calls==[pd.Timestamp('2022-01-01'),pd.Timestamp('2022-07-01')]
    clock.get(pd.Timestamp('2022-12-01'),'S5',market,None,None)
    assert len(calls)==2
    broken=module.Clock()
    def error(*args):raise ValueError('bad selected before cold')
    monkeypatch.setattr(module,'support',error)
    with pytest.raises(ValueError):broken.get(pd.Timestamp('2022-08-01'),'S5',market,None,None)
    monkeypatch.setattr(module,'support',cold)
    with pytest.raises(ValueError):broken.get(pd.Timestamp('2022-08-02'),'S5',market,None,None)
    assert len(broken.snapshots)==0 and len(calls)==2


def test_own_clock_jan_valid_no_july_even_lazy(monkeypatch):
    import c113_independent_clock as module
    clock=module.Clock();snapshot={'status':'VALID','cutoff':'2022-01-01T00:00:00'}
    clock.snapshots['S5',pd.Timestamp('2022-01-01')]=snapshot
    def forbidden(*args):raise AssertionError('Unexpected July request')
    monkeypatch.setattr(module,'support',forbidden)
    assert clock.get(pd.Timestamp('2022-11-01'),'S5',{'bary':{}},None,None) is snapshot


def test_own_teacher_whole_financial_day_golden():
    from c110_independent_papers import whole_teacher
    from c107_independent_teacher import unit_excess
    from c113_independent_teacher import label
    from c110_independent_source import prepare
    from c113_independent_fixtures import raw
    frame=raw().iloc[:49*25].copy();ctx=prepare(frame,'AFLT')
    start=pd.Timestamp(frame.vremya.iloc[49*22+12]);times=pd.DatetimeIndex(frame.vremya)
    entry=int(times.searchsorted(start+pd.Timedelta(minutes=10)))
    endtime=times[entry].normalize()+pd.offsets.BDay(1)+pd.Timedelta(minutes=630)
    exit_bar=int(times.searchsorted(endtime));end=times[exit_bar].normalize()+pd.Timedelta(days=1)
    calendar=pd.DatetimeIndex(frame.vremya.dt.normalize().unique());rates=pd.Series(.10,index=calendar)
    item=['AFLT',start.isoformat(),times[entry].isoformat(),times[exit_bar].isoformat(),end.isoformat()]
    public,days,fitted=label(ctx,item,'S5',dict(dni=calendar,stavka=rates),set())
    full=unit_excess(ctx['bars'],calendar,rates,entry,exit_bar)
    assert int(public['Y'])==full['ticks'] and fitted['Y']==full['ticks']
    assert abs(sum(d['net']-d['rf_cost'] for d in days)-full['y_exc'])<1e-14
    assert sum(full['days'].fee)==.001 and full['days'].dividend.sum()>0
    assert public['W']==public['A'] and int(public['A'])==2


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c113_generated import markets,synthetic_provenance
    from c113_reproduce import operations
    from c113_pipeline import callbacks as author_callbacks
    from c113_independent_pipeline import callbacks as own_callbacks,score_result,CENTRES
    from c113_stage import run_stage
    from c113_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c113_both_'+str(cash))
    full,standard,original,_=markets(cash=cash);descriptors=operations()
    outputs={}
    for role,callback in (('author',author_callbacks),('independent',own_callbacks)):
        outputs[role]=out/role
        result=run_stage(outputs[role],callback(full,standard,original,descriptors),synthetic_provenance(full),
            role=role,**({'scorer':score_result} if role=='independent' else {}))
        for name in CENTRES:
            metrics=result[name]['primary']
            assert len(metrics['years'])==7
            if cash:assert metrics['vhodov']==0 and metrics['sharpe_ew']==0
            else:assert metrics['vhodov']>0
    compared=compare_saved(outputs['author'],outputs['independent'])
    assert compared['money_views']==14 and compared['position_arrays']==238
    return outputs,compared,cash


def test_generated_both(both_archive):
    _,compared,cash=both_archive
    assert compared['money_views']==14 and compared['position_arrays']==238
    print('C113_BOTH_CASH_PASS' if cash else 'C113_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C113:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('background','bg_days','predictions','snapshots','ledger','positions'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c113_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


def test_saved_only_no_source_teacher_fit_or_execution(both_archive,monkeypatch):
    from c113_saved import verify_artifacts
    import c113_pipeline,c113_independent_pipeline,c113_independent_clock,c113_independent_teacher,c113_models,c113_independent_models,c113_training
    def forbidden(*args,**kwargs):raise AssertionError('Strategy recomputation in saved-only verifier')
    for module,name in ((c113_pipeline,'central_result'),(c113_independent_pipeline,'central_result'),
        (c113_independent_clock,'support'),(c113_independent_teacher,'label'),(c113_models,'fit'),(c113_independent_models,'fit'),
        (c113_training,'fit'),(c113_training,'unit_excess'),(c113_training,'support'),
        (c113_pipeline,'simulate'),(c113_independent_pipeline,'simulate'),
        (c113_independent_clock,'fit'),(c113_independent_teacher,'whole_teacher')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


def test_saved_metadata_id_link_corruption(both_archive,tmp_path):
    import shutil
    from c113_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['author'],target)
    path=primary(target);value=json.loads(path.read_text());value['views']['primary']['metadata']['teacher_requests']+=1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):verify_artifacts(target)


@pytest.mark.parametrize('bad',('missing_year','extra_year','empty_calendar','duplicate_calendar','omitted_date'))
def test_own_financial_year_calendar_contract(bad):
    from c113_independent_pipeline import central_result
    from c113_independent_fixtures import markets
    full,*_=markets(cash=True);years=None
    if bad=='missing_year':years=list(range(2016,2022))
    elif bad=='extra_year':years=list(range(2015,2023))
    elif bad=='empty_calendar':full['dni']=pd.DatetimeIndex([])
    elif bad=='duplicate_calendar':full['dni']=full['dni'].append(full['dni'][-1:])
    else:full['dni']=full['dni'][1:]
    with pytest.raises(ValueError):central_result(full,'C113:S5-1',years=years)



def test_author_clock_jan_cold_to_july_and_terminal_error(monkeypatch):
    import c113_training as module
    from types import SimpleNamespace
    calls=[]
    def cold(basket,strategy,cutoff):
        calls.append(cutoff);return dict(selected=[],counts={'MISSING':1},N=0,status='COLD')
    monkeypatch.setattr(module,'support',cold)
    training=module.Training({'bary':{}},{},{},'C113:S5-1')
    event=SimpleNamespace(signal_time=pd.Timestamp('2022-08-03 11:10'),signal_start=pd.Timestamp('2022-08-03 11:00'),
        ticker='AFLT',source_id='fixed',bar=0,admission_ready=True,x0=0.,x1=1.)
    assert training.predict(event,1)[-2:] == [False,False]
    assert calls==[pd.Timestamp('2022-01-01'),pd.Timestamp('2022-07-01')]
    training.predict(event,1);assert len(calls)==2
    broken=module.Training({'bary':{}},{},{},'C113:S5-1')
    def error(*args):raise ValueError('bad selected before cold')
    monkeypatch.setattr(module,'support',error)
    with pytest.raises(ValueError):broken.predict(event,1)
    monkeypatch.setattr(module,'support',cold)
    with pytest.raises(RuntimeError):broken.predict(event,1)
    assert len(calls)==2 and len(broken.snapshots)==0


@pytest.mark.parametrize('which',('snapshot_n','snapshot_sum','day_net','background_Y','background_z','background_cell'))
def test_saved_leaf_resealed_semantic_corruptions(both_archive,which):
    from c113_saved_bg import verify_examples
    outputs,_,cash=both_archive
    root=outputs['independent'];manifest=json.loads(primary(root).read_text());view=manifest['views']['primary']
    tables={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:
        assert tables['background'].empty
        return
    raw={t:f.reset_index(drop=True) for t,f in tables['positions'].groupby('ticker',sort=False)}
    if which.startswith('snapshot'):
        model=json.loads(tables['snapshots'].payload.iloc[0])
        if which=='snapshot_n':model['N']+=1
        else:model['buckets']['*']['sum']=str(int(model['buckets']['*']['sum'])+1)
        tables['snapshots'].loc[0,'payload']=json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False)
    elif which=='day_net':tables['bg_days'].loc[0,'net']+=.01
    elif which=='background_Y':tables['background'].loc[0,'Y']=str(int(tables['background'].Y.iloc[0])+1)
    elif which=='background_z':tables['background'].loc[0,'z']=1-int(tables['background'].z.iloc[0])
    else:tables['background'].loc[0,'c']='1111' if tables['background'].c.iloc[0]!='1111' else '0000'
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_examples(tables,view['metadata'],raw,'S5')


@pytest.mark.parametrize('role',('author','independent'))
def test_stage_late_teacher_error_persists_partial_attempt_binding(tmp_path,monkeypatch,role):
    from c113_stage import guarded
    from c113_store import RunStore
    from c113_generated import markets,synthetic_provenance
    from c104_artifacts import file_sha
    full,*_=markets();calls=[]
    if role=='author':
        import c113_training as module
        from c113_pipeline import central_result
        original=module.unit_excess
        def fail_second(*args,**kwargs):
            calls.append(1)
            if len(calls)==2:raise ValueError('injected late teacher failure')
            return original(*args,**kwargs)
        monkeypatch.setattr(module,'unit_excess',fail_second)
    else:
        import c113_independent_clock as module
        from c113_independent_pipeline import central_result
        original=module.label
        def fail_second(*args,**kwargs):
            calls.append(1)
            if len(calls)==2:raise ValueError('injected late teacher failure')
            return original(*args,**kwargs)
        monkeypatch.setattr(module,'label',fail_second)
    name='C113:S5-1';store=RunStore(tmp_path/role,dict(synthetic_provenance(full),role=role))
    callback=lambda:central_result(full,name)
    with pytest.raises(ValueError,match='injected late teacher failure'):
        store.evaluate(name,'S5',lambda:guarded(callback,name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[e for e in events if e['status']=='START'];errors=[e for e in events if e['status']=='ERROR']
    partials=[e for e in events if e['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    assert starts[0]['attempt_id']==errors[0]['attempt_id']
    partial=json.loads((store.root/partials[0]['manifest']).read_text())
    assert partial['attempt_id']==starts[0]['attempt_id']
    assert {'background','bg_days','snapshots','predictions'}.issubset(partial['artifacts'])
    assert pd.read_parquet(store.root/partial['artifacts']['background']['path']).shape[0]==1
    for record in partial['artifacts'].values():assert file_sha(store.root/record['path'])==record['sha256']
    assert not (store.root/'completion.json').exists()
