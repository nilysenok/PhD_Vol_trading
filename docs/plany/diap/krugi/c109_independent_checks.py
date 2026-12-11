"""Rich generated-only C109 gates; run serially after mutual source/helper freeze."""
import copy
import json
from pathlib import Path
import resource
import time
import numpy as np
import pandas as pd
import pytest
import c104_artifacts as artifacts
from c109_independent_fixtures import callbacks,lifecycle_provenance,positive_market


def tables_at(out):
    from c109_independent_stage import payloads
    root,records=payloads(out)
    return {name:{key:pd.read_parquet(root/r['path']) for key,r in manifest['views']['primary']['artifacts'].items()}
            for name,manifest in records.items() if not name.startswith('control')}


def rich_wave(tmp_path):
    import c109_independent_pipeline as own
    import c109_independent_stage as checker
    import c109_pipeline as author
    import c109_stage as stage
    import c109_reproduce as author_cli
    from c109_independent_compare import compare
    summaries={};outputs={}
    for role,pipeline,runner in (('independent',own,checker),('author',author,stage)):
        out=tmp_path/role;started=time.perf_counter()
        runner.run_stage(out,callbacks(pipeline.central_result,positive=True),lifecycle_provenance(),role=role)
        elapsed=time.perf_counter()-started;tables=tables_at(out);outputs[role]=out
        for name,view in tables.items():
            fits=view['model_fits'];selected=view['model_selected']
            assert fits.loc[fits.year==2015,'valid'].all()
            assert fits.loc[fits.valid,'n'].min()>=1000
            assert (view['positions'].position>0).any()
            if name.endswith('-1'):
                assert selected.loc[selected.year==2017,'weight'].map(int).max()>1
                models=[json.loads(s) for s in view['model_models'].model_json if s!='null']
                assert any('feature' in t for m in models for t in m['trees'])
        assert checker.verify(out)['views']==14
        assert author_cli.verify_artifacts(out)['semantics']['status']=='PASS'
        summaries[role]=dict(out=str(out),callback_seconds=elapsed,
            process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            interpretation='cumulative pytest-process peak; platform RSS units in producer')
        print('C109_GENERATED_POSITIVE['+role+']='+str(out),flush=True)
    result=compare(outputs['independent'],outputs['author'])
    assert result['status']=='PASS' and result['arrays']==238 and result['views']==14
    (tmp_path/'rich_summary.json').write_text(json.dumps(dict(roles=summaries,comparison=result),sort_keys=True)+'\n')
    return outputs


def cold_wave(tmp_path):
    import c109_independent_pipeline as own
    import c109_pipeline as author
    from c109_independent_saved import verify_candidate
    for role,module in (('independent',own),('author',author)):
        caches={False:{},True:{}}
        markets={r:positive_market(r,cold=True) for r in caches}
        for name in ('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'):
            recovery=not name.endswith('-3')
            view=module.central_result(markets[recovery],name,years=[2015],cache=caches[recovery])['views']['primary']
            tables=view['tables'];fits=tables['model_fits']
            jan=fits.loc[pd.to_datetime(fits.fit_cutoff).dt.month==1]
            july=fits.loc[pd.to_datetime(fits.fit_cutoff).dt.month==7]
            assert (jan.reason=='cold_train').all() and (jan.n<1000).all()
            assert len(july)==len(jan) and july.valid.all() and (july.n>=1000).all()
            positions=tables['positions'];times=pd.to_datetime(positions.vremya)
            assert not positions.loc[times<pd.Timestamp('2015-07-01'),'position'].any()
            assert positions.loc[times>=pd.Timestamp('2015-07-01'),'position'].any()
            assert verify_candidate(tables,name,policy_years=[2015])['fit_calls']==0
        print('C109_GENERATED_COLD_JULY['+role+']=all6PASS',flush=True)


def check_small_lifecycle_errors(tmp_path):
    import c109_independent_stage as checker
    import c109_stage as stage
    import c109_independent_pipeline as own
    for role,module in (('independent',checker),('author',stage)):
        functions=callbacks(own.central_result)
        def fail():
            raise RuntimeError('injected fourth callback')
        functions['S5-2']=fail
        out=tmp_path/role
        with pytest.raises(RuntimeError,match='injected fourth'):
            module.run_stage(out,functions,lifecycle_provenance(),role=role)
        events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
        assert sum(e['status']=='START' for e in events)==4
        assert sum(e['status']=='SUCCESS' for e in events)==3
        assert events[-1]['status']=='RUN_ERROR' and not (out/'completion.json').exists()
        assert artifacts.verify(out,require_complete=False)['status']=='INCOMPLETE'


def _edit(root,name,key,mutate):
    from c109_independent_stage import payloads
    base,records=payloads(root);record=records[name]['views']['primary']['artifacts'][key]
    path=base/record['path'];frame=pd.read_parquet(path);changed=mutate(frame)
    (frame if changed is None else changed).to_parquet(path,index=False)


def corrupt(root,kind):
    if kind=='trace_float':
        def floating(frame):
            frame['gain_numerator']=frame.gain_numerator.map(lambda v:float(v) if pd.notna(v) else np.nan)
        _edit(root,'S5-1','model_trace',floating)
    elif kind=='trace_delete':
        _edit(root,'S5-1','model_trace',lambda frame:frame.iloc[1:].reset_index(drop=True))
    elif kind=='missing_predictions':
        _edit(root,'S5-1','model_predictions',lambda frame:frame.iloc[1:].reset_index(drop=True))
    elif kind=='stale_snapshot':
        def stale(frame):
            frame.loc[0,'fit_cutoff']=pd.Timestamp('2017-01-01')
        _edit(root,'S5-1','campaigns',stale)
    elif kind=='U_mask':
        def bad_mask(frame):
            i=frame.index[frame.active.astype(bool)&frame.win.astype(bool)][0]
            frame.loc[i,'u']=-1;frame.loc[i,'win']=False
        _edit(root,'S5-2','paper_days',bad_mask)
    elif kind=='ridge_fraction':
        def fraction(frame):
            i=next(i for i,s in enumerate(frame.model_json) if s!='null')
            model=json.loads(frame.loc[i,'model_json'])
            model['coefficients'][0][0]=str(int(model['coefficients'][0][0])+1)
            frame.loc[i,'model_json']=json.dumps(model,sort_keys=True,separators=(',',':'))
        _edit(root,'S5-3','model_models',fraction)
    elif kind=='coherent_feature':
        for key in ('opportunities','paper_campaigns','model_selected'):
            _edit(root,'S5-1',key,lambda frame:frame.assign(x0=frame.x0+.01))
    elif kind=='foreign_ID':
        def foreign(frame):
            frame.loc[0,'sample_id']=str(frame.loc[0,'sample_id'])+'|FOREIGN'
        _edit(root,'S5-1','paper_days',foreign)
    else:
        raise AssertionError('unknown corruption')


def resealed_case(tmp_path,outputs,kind):
    import shutil
    from c107_independent_fixtures import reseal
    from c109_independent_stage import verify
    import c109_reproduce as author_cli
    out=tmp_path/kind;shutil.copytree(outputs['independent'],out)
    corrupt(out,kind);reseal(out)
    with pytest.raises((ValueError,AssertionError,TypeError,KeyError)):
        verify(out)
    with pytest.raises((ValueError,AssertionError,TypeError,KeyError)):
        author_cli.verify_artifacts(out)


def saved_no_hidden_calls(monkeypatch,outputs):
    import importlib
    calls=[]
    def fail(*args,**kwargs):
        calls.append('forbidden');raise AssertionError('saved reader attempted markets/fit/strategy')
    targets={'c105_inputs':('load_markets',),'c109_training':('fit_cutoff','train_schedule'),
        'c109_independent_training':('fit_cutoff','train_schedule'),
        'c109_models':('fit_integer',),'c109_independent_fit':('fit_integer','fit_histogram'),
        'c109_ridge':('fit_ridge',),'c109_independent_ridge':('fit_ridge',),
        'c109_execution':('execute',),'c109_independent_execution':('execute',),
        'c109_pipeline':('central_result',),'c109_independent_pipeline':('central_result',),
        'c_dannye':('chitat_bary',),'c_dvizhok':('poschitat',)}
    for module,names in targets.items():
        for name in names:
            monkeypatch.setattr(importlib.import_module(module),name,fail)
    from c109_independent_stage import verify
    import c109_reproduce as author_cli
    for root in outputs.values():
        assert verify(root)['views']==14
        assert author_cli.verify_artifacts(root)['semantics']['status']=='PASS'
    assert calls==[]


def cli_guard(tmp_path,monkeypatch):
    import c105_inputs
    import c109_reproduce as author
    import c109_independent_run as own
    from c109_independent_proof import bindings
    proof=dict(bindings(),status='PASS',source_stable=True,exit_code=0,synthetic_guard_fixture=True,
        executed_command=['python3','-m','pytest','tests/diap/test_c109_research.py','-q'])
    path=tmp_path/'guard-fixture-only.json';path.write_text(json.dumps(proof))
    calls=[]
    def fail():
        calls.append('ETL');raise RuntimeError('injected ETL failure, no market read')
    monkeypatch.setattr(c105_inputs,'load_markets',fail)
    for role,run in (('independent',own.production_run),('author',author.run)):
        out=tmp_path/role
        with pytest.raises((ValueError,PermissionError)):
            run(out,'NO_GO',path)
        assert not out.exists() and calls==[]
        stale=dict(proof,environment=dict(proof['environment'],numpy='WRONG'))
        stale_path=tmp_path/(role+'-stale.json');stale_path.write_text(json.dumps(stale))
        with pytest.raises((ValueError,PermissionError)):
            run(out,'ROOT_GO_C109_SYNTHETICTESTONLY',stale_path)
        assert not out.exists() and calls==[]
        with pytest.raises(RuntimeError,match='injected ETL failure'):
            run(out,'ROOT_GO_C109_SYNTHETICTESTONLY',path)
        events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
        assert events[0]['status']=='RUN_START' and events[-1]['status']=='RUN_ERROR'
        assert not any(e['status']=='START' for e in events) and not (out/'selected').exists()
        calls.clear()


def archive_protocol(tmp_path,monkeypatch):
    """Wiring mock of real source protocol only; NOT a real-rate/financial RUN proof."""
    import c109_saved as author
    from c109_independent_stage import _input_boundary
    from c109_independent_archive import archive
    from c109_independent_proof import bindings
    from c104_provenance import target_snapshot
    root=Path(__file__).resolve().parents[4]
    proof=dict(bindings(),status='PASS',source_stable=True,exit_code=0)
    authorization=dict(parent_go='ROOT_GO_C109_SYNTHETICTESTONLY',synthetic=proof)
    data=dict(proof,round='C109',role='independent',paper_namespace='c109_counterfactual_unit_excess_and_day_utility',
        target_csv=target_snapshot(root/'docs/plany/diap/celi_chestnyj.csv'),policy_years=list(range(2015,2022)),
        selected_sources={'wiring_mock':'not financial evidence'},authorization=authorization,
        rate_view=dict(view_id='C105_CBR_EFFECTIVE_2014_V1',units='annual_fraction',selected_hashes={str(i):'FAKE' for i in range(4)}))
    store=artifacts.RunStore(tmp_path/'protocol',data);archive(store,data,authorization)
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    monkeypatch.setattr(author,'archived_actions',lambda *args:{'wiring_mock':True})
    assert author.source_proof(store.root,data,events,True)=={'wiring_mock':True}
    _input_boundary(data,store.root)


def crossing_year_snapshot(invalid):
    import c109_execution as author
    import c109_independent_execution as own
    from c109_independent_fixtures import execution_case,selected_samples
    from c109_independent_training import train_schedule
    frames,opps,_=execution_case('S5-2',day='2021-12-31')
    tail=pd.to_datetime(['2022-01-03 11:50','2022-01-03 12:00','2022-01-03 12:10',
                         '2022-01-03 12:20','2022-01-06 10:00'])
    for ticker,raw in frames.items():
        extra=pd.DataFrame(dict(vremya=tail,den=tail.normalize(),open=100.,close=100.,
            high=101.,low=99.,volume=1.,div=0.))
        frames[ticker]=pd.concat([raw,extra],ignore_index=True)
        frames[ticker][['open','close']]=100.
    opps['lower']=90.;opps['target']=110.
    second=opps.copy();second['day']=pd.Timestamp('2022-01-03');second['signal_time']=pd.Timestamp('2022-01-03 12:00');second['signal_bar']=4
    opps=pd.concat([opps,second],ignore_index=True)
    samples=selected_samples('S5-2',999)
    extra=selected_samples('S5-2',1,signal='2021-06-01',label='2021-06-30');extra['sample_id']='JulyNew'
    samples=pd.concat([samples,extra],ignore_index=True)
    if invalid:
        bad=selected_samples('S5-2',1,signal='2021-11-01',label='2021-12-30')
        bad['sample_id']='JanInvalid';bad['y_exc']=np.nan
        samples=pd.concat([samples,bad],ignore_index=True)
    times=pd.DatetimeIndex(frames[next(iter(frames))].vremya)
    schedule=train_schedule(samples,'S5-2',[2021,2022],observed_times=times.union(times+pd.Timedelta(minutes=10)))
    assert [b['reason'] for b in schedule]==['cold_train','valid','invalid_selected' if invalid else 'valid']
    for module in (own,author):
        result=module.execute(frames,opps,schedule,'S5-2')
        for value in result.values():
            assert value['position'].tolist()==[0.,1.,1.,1.,1.,1.,1.,1.,0.]
            campaign=value['campaigns'].iloc[0]
            assert campaign.fit_cutoff==pd.Timestamp('2021-07-01')
            assert campaign.model_id==schedule[1]['model_id']!=schedule[2]['model_id']
            assert value['ledger'].model_id.nunique()==1


def causal_future_prefix():
    import c107_features as author
    from c109_independent_features import noon_features
    from c107_independent_fixtures import features_fixture
    frames,levels,day=features_fixture()
    expected=noon_features(frames,levels,day)
    for frame in frames.values():
        frame.loc[12:,['open','high','low','close','volume']]=9999.
    actual=author.noon_features(dict(reversed(list(frames.items()))),levels,day)
    own=noon_features(frames,levels,day)
    for ticker in frames:
        assert actual[ticker]['features']==own[ticker]['features']==expected[ticker]['features']
        assert list(actual[ticker]['bins'])==expected[ticker]['bins']
    from c109_independent_training import fit_cutoff
    import c109_training as training
    from c109_independent_fixtures import selected_samples
    samples=selected_samples('S5-2',1001)
    samples.loc[1000,'label_end']=pd.Timestamp('2022-01-02')
    for fitting in (training.fit_cutoff,fit_cutoff):
        before=fitting(samples,'S5-2',pd.Timestamp('2022-01-01'))
        changed=samples.copy();changed.loc[1000,'y_exc']=np.nan;changed.loc[1000,'x0']=np.inf
        after=fitting(changed,'S5-2',pd.Timestamp('2022-01-01'))
        assert before['valid'] and before['model_id']==after['model_id'] and before['selected_ids']==after['selected_ids']
