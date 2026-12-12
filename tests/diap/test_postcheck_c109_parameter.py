"""Named sparse17 publisher RED; generated execution, fixed snapshots, zero fits."""
from pathlib import Path
import numbers
import sys
import numpy as np
import pandas as pd
import pytest

BASE=Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0,str(BASE))
import c109_execution as execution
import c109_pipeline as pipeline
import c109_persistence as publication
from c109_spec import GROUPS

TICKERS=sorted(t for group in GROUPS for t in group)


def supplied_snapshots():
    # A declared predict-only constant snapshot, not evidence of training/support.
    cutoff=pd.Timestamp('2015-01-01');name='S5-3'
    model=dict(kind='ridge',coefficients=[['200000','1']]+[['0','1'] for _ in range(8)])
    return [dict(name=name,year=2015,group=g,ablation=False,parameter=150000,
        fit_cutoff=cutoff,request_time=pd.Timestamp('2015-01-05 11:50'),
        valid=True,reason='valid',model_id='supplied_group'+str(g),
        fit_id='supplied_group'+str(g),models={'return':model}) for g in range(3)]


def sparse_execution(populated):
    times=pd.date_range('2015-01-05 11:50',periods=4,freq='10min')
    frames={t:pd.DataFrame(dict(vremya=times,den=times.normalize(),open=100.,
        high=101.,low=99.,close=100.,volume=1.,div=0.)) for t in TICKERS}
    rows=[]
    for i,ticker in enumerate(TICKERS):
        row=dict(ticker=ticker,day=times[0].normalize(),signal_bar=0,
            signal_time=times[1],ready=True,eligible=i<populated,
            parameter=150000,lower=90.,target=110.,deadline_days=2)
        row.update({'x'+str(j):0. for j in range(8)})
        row.update({'b'+str(j):3 for j in range(8)});rows.append(row)
    result=execution.execute(frames,pd.DataFrame(rows),supplied_snapshots(),'S5-3')
    assert len(result)==17
    assert sum(bool((v['position']>0).any()) for v in result.values())==populated
    return result


@pytest.mark.parametrize('populated',[0,13,16,17])
def test_sparse17_execution_publication_parquet_integer_parameter(tmp_path,monkeypatch,populated):
    def forbidden(*args,**kwargs):
        raise AssertionError('No fit or ETL is permitted in publisher regression')
    import c109_models,c109_ridge,c109_training,c105_inputs
    for module,names in ((c109_models,['fit_integer']),(c109_ridge,['fit_ridge']),
            (c109_training,['fit_cutoff','train_schedule']),(c105_inputs,['load_markets'])):
        for name in names:monkeypatch.setattr(module,name,forbidden)
    executed=sparse_execution(populated)
    campaigns=pipeline.execution_tables(executed)['campaigns']
    path=tmp_path/'campaigns.parquet';campaigns.to_parquet(path,index=False)
    saved=pd.read_parquet(path)
    assert len(saved)==populated
    if not populated:
        assert saved.empty
        return
    assert set(saved.ticker)==set(TICKERS[:populated])
    assert saved.parameter.eq(150000).all()
    assert all(isinstance(v,numbers.Integral) and not isinstance(v,bool)
               for v in saved.parameter), 'campaigns.parameter must retain integer schema after sparse concat'


@pytest.mark.parametrize('bad',[.5,np.nan,np.inf,-np.inf,True,'150000',2**63,-2**63-1,float(2**53)])
def test_parameter_publication_rejects_noncanonical_values(bad):
    # Validate BEFORE shared scalar inference can conceal bool or numeric-string origin.
    frame=pd.DataFrame({'parameter':pd.Series([150000,bad],dtype=object)})
    with pytest.raises((ValueError,TypeError,OverflowError)):
        publication.persisted(frame)


def test_parameter_publication_integral_float_and_nullable_readback(tmp_path):
    frame=pd.DataFrame({'parameter':pd.Series([150000,150000.,None,pd.NA],dtype=object)})
    path=tmp_path/'parameter.parquet';publication.persisted(frame).to_parquet(path,index=False)
    saved=pd.read_parquet(path).parameter
    assert saved.isna().tolist()==[False,False,True,True]
    assert all(isinstance(v,numbers.Integral) and not isinstance(v,bool) for v in saved.dropna())


def adapter_case():
    from postcheck_c109_parameter_fixtures import tiny_view
    return tiny_view()


def adapt(tables,metadata,bindings,**kwargs):
    from postcheck_c109_parameter_view import canonical_view
    from c109_spec import parameter_for
    return canonical_view(tables,metadata,kwargs.get('name','S5-3'),
        kwargs.get('role','author'),'primary',bindings,parameter_for)


def test_canonical_view_exact_one_column_and_original_strict_fail():
    from postcheck_c109_parameter_view import frame_hash
    from c109_independent_saved_models import exact
    tables,metadata,bindings=adapter_case();before=frame_hash(tables['campaigns'])
    with pytest.raises(ValueError):exact(tables['campaigns'].parameter.iloc[0])
    logical,certificate=adapt(tables,metadata,bindings)
    assert frame_hash(tables['campaigns'])==before
    assert logical['campaigns'].parameter.dtype==np.dtype('int64')
    assert logical['campaigns'].parameter.iloc[0]==150000
    assert certificate['rows']==1 and certificate['changes'][0]['new_integer']==150000
    for key in ('opportunities','model_fits'):assert logical[key] is tables[key]


@pytest.mark.parametrize('bad',[None,pd.NA,True,'150000',.5,np.nan,np.inf,-np.inf,float(2**53),150001.,2**63])
def test_canonical_view_rejects_bad_campaign_value(bad):
    tables,metadata,bindings=adapter_case()
    tables['campaigns']['parameter']=pd.Series([bad],dtype=object)
    with pytest.raises((ValueError,TypeError,OverflowError)):adapt(tables,metadata,bindings)


@pytest.mark.parametrize('authority',['manifest_missing','manifest_none','manifest_float','manifest_bool',
    'manifest_wrong','opportunity_float','opportunity_wrong','fit_float','fit_wrong','orphan',
    'duplicate_opportunity','duplicate_fit','group','cutoff','signal_bar','missing_campaign','missing_integrity'])
def test_canonical_view_rejects_authority_or_identity_mismatch(authority):
    tables,metadata,bindings=adapter_case()
    if authority=='manifest_missing':del metadata['parameter']
    elif authority.startswith('manifest_'):
        metadata['parameter']={'manifest_none':None,'manifest_float':150000.,'manifest_bool':True,'manifest_wrong':150001}[authority]
    elif authority in ('opportunity_float','opportunity_wrong','fit_float','fit_wrong'):
        key='opportunities' if authority.startswith('opportunity') else 'model_fits'
        tables[key]['parameter']=150000. if authority.endswith('float') else 150001
    elif authority=='orphan':tables['campaigns'].loc[0,'model_id']='foreign'
    elif authority.startswith('duplicate_'):
        key='opportunities' if authority.endswith('opportunity') else 'model_fits'
        tables[key]=pd.concat([tables[key],tables[key]],ignore_index=True)
    elif authority=='group':tables['campaigns'].loc[0,'group']=1
    elif authority=='cutoff':tables['campaigns'].loc[0,'fit_cutoff']=pd.Timestamp('2015-01-01')
    elif authority=='signal_bar':tables['campaigns'].loc[0,'signal_bar']=5
    elif authority=='missing_campaign':tables['campaigns']=tables['campaigns'].drop(columns='parameter')
    else:bindings['original_integrity_verified']=False
    with pytest.raises((ValueError,TypeError,KeyError)):adapt(tables,metadata,bindings)


def test_canonical_view_does_not_fabricate_own_column_or_change_other_cells():
    from postcheck_c109_parameter_view import unchanged
    tables,metadata,bindings=adapter_case()
    tables['campaigns']=tables['campaigns'].drop(columns='parameter')
    logical,cert=adapt(tables,metadata,bindings,role='independent')
    assert 'parameter' not in logical['campaigns'] and not cert['changes']
    tables,metadata,bindings=adapter_case();logical,_=adapt(tables,metadata,bindings)
    logical['campaigns'].loc[0,'lower']=98.
    with pytest.raises(AssertionError):unchanged(tables['campaigns'],logical['campaigns'])


def test_canonical_view_rejects_unexpected_float32_schema():
    tables,metadata,bindings=adapter_case()
    tables['campaigns']['parameter']=tables['campaigns'].parameter.astype('float32')
    with pytest.raises(ValueError):adapt(tables,metadata,bindings)


def test_pinned_source_context_isolated_native_source_proof(tmp_path):
    from postcheck_c109_parameter_fixtures import context_pair,source_preflight
    context=context_pair(tmp_path);result=source_preflight(context,tmp_path)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PINNED_SOURCE_CONTEXT_PASS' in result.stdout


@pytest.mark.parametrize('kind',['source','contract','extra','symlink','context_json','original_archive'])
def test_pinned_context_rejects_changed_or_mixed_evidence(tmp_path,kind):
    from postcheck_c109_parameter_fixtures import context_pair
    from postcheck_c109_parameter_context import verify_context
    context=context_pair(tmp_path);mirror=Path(context['mirror'])
    if kind=='context_json':context['environment']['numpy']='WRONG'
    elif kind=='extra':(mirror/'foreign.py').write_text('pass\n')
    elif kind=='symlink':(mirror/'foreign.py').symlink_to(mirror/'docs/plany/diap/krugi/c109_models.py')
    else:
        key=next(iter(context['roles']['author']['code_sha256' if kind!='contract' else 'contract_sha256']))
        path=Path(context['roles']['author']['files'][key]) if kind=='original_archive' else mirror/key
        path.chmod(0o644);path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError):verify_context(context)


def test_pinned_context_rejects_existing_directory(tmp_path):
    from postcheck_c109_parameter_fixtures import context_pair
    from postcheck_c109_parameter_run import qualification
    from postcheck_c109_parameter_context import prepare_context
    c=context_pair(tmp_path)
    with pytest.raises(FileExistsError):
        prepare_context(c['roles']['independent']['out'],c['roles']['author']['out'],
            Path(c['mirror']).parent,qualification(c['environment']))


@pytest.mark.parametrize('kind',['packages_missing','package_origin','live_module'])
def test_isolated_worker_rejects_wrong_package_or_live_origin(tmp_path,kind):
    import hashlib,json
    from postcheck_c109_parameter_fixtures import context_pair,source_preflight
    from postcheck_c109_parameter_context import canonical
    context=context_pair(tmp_path)
    if kind=='packages_missing':context['packages']['roots']=[]
    elif kind=='package_origin':
        context['packages']['files']={k:v for k,v in context['packages']['files'].items() if '/pandas/' not in k}
    else:
        # A qualified source namespace cannot be replaced by an arbitrary live overlay root.
        context['overlay']=str(BASE)
    data=dict(context);data.pop('context_sha256')
    context['context_sha256']=hashlib.sha256(canonical(data).encode()).hexdigest()
    result=source_preflight(context,tmp_path)
    assert result.returncode!=0


def test_generated_full_outer_semantic_and_compare_protocol(tmp_path):
    from postcheck_c109_parameter_fixtures import qualified_generated_pair
    from postcheck_c109_parameter_run import run_postcheck
    outputs,environment=qualified_generated_pair(tmp_path)
    report=run_postcheck(outputs['independent'],outputs['author'],tmp_path/'postcheck',environment=environment)
    assert report['status']=='CANONICAL_CONTENT_PASS'
    assert report['comparison']['arrays']==238 and report['comparison']['views']==14
    assert report['financial_reruns']==report['fit_calls']==report['external_market_calls']==0


def test_integration_generated_rich_canonical_views(tmp_path):
    import os,json
    from postcheck_c109_parameter_replay import replay_generated_pair
    from postcheck_c109_parameter_run import run_postcheck
    base=os.environ.get('POSTCHECK_C109_GENERATED_EVIDENCE_ROOT')
    assert base,'Only outer producer supplies preceding old63 genuine BOTH fixtures'
    root=Path(base).resolve()
    # pytest also publishes a 'current' symlink to its numbered fixture.
    summaries=[p for p in root.glob('c109_genuine*/rich_summary.json')
               if not p.parent.is_symlink() and not p.is_symlink()]
    assert len(summaries)==1
    summary=json.loads(summaries[0].read_text())
    original={role:Path(summary['roles'][role]['out']) for role in ('independent','author')}
    assert all(p.resolve().is_relative_to(root) for p in original.values())
    outputs,environment=replay_generated_pair(original,tmp_path/'replayed_generated')
    report=run_postcheck(outputs['independent'],outputs['author'],tmp_path/'logical',environment=environment)
    assert report['status']=='CANONICAL_CONTENT_PASS' and report['comparison']['arrays']==238
    assert {r['name'] for r in report['roles']['author']['original_strict_failures']}=={'S5-3','S6-3'}
    assert all(c['changes'] for c in report['roles']['author']['certificates'] if c.get('name') in ('S5-3','S6-3'))
    print('POSTCHECK_C109_GENERATED_RICH_CANONICAL='+str(tmp_path/'logical'),flush=True)


@pytest.fixture(scope='module')
def generated_complete_pair(tmp_path_factory):
    from postcheck_c109_parameter_fixtures import qualified_generated_pair
    return qualified_generated_pair(tmp_path_factory.mktemp('postcheck_complete'))


@pytest.mark.parametrize('kind',['AUX','money3e-12','position_array','position','states','decisions'])
def test_union_comparison_rejects_missing_or_changed_evidence(generated_complete_pair,kind):
    import copy,json
    from postcheck_c109_parameter_audit import load_view
    from postcheck_c109_parameter_compare import compare_tables
    root=generated_complete_pair[0]['author']
    events=[json.loads(s) for s in (root/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='S5-1')
    view=json.loads((root/event['manifest']).read_text())['views']['primary']
    a=load_view(root,view);b={k:v.copy(deep=True) for k,v in a.items()}
    am=copy.deepcopy(view['metrics']);bm=copy.deepcopy(am)
    if kind=='AUX':del bm['sharpe_den']
    elif kind=='money3e-12':bm['dohodnost_pct']+=3e-12
    elif kind=='position_array':b['positions']=b['positions'].iloc[1:].copy()
    elif kind=='position':b['positions'].loc[0,'position']=1.
    elif kind=='states':b['states']=b['states'].iloc[1:].copy()
    else:b['decisions'].loc[0,'action']='FOREIGN'
    with pytest.raises((ValueError,AssertionError)):
        compare_tables(a,b,am,bm,True)


@pytest.mark.parametrize('kind',['view','requests','policy_years','primary','input_route'])
def test_all_outer_predicates_survive_resealed_mutations(tmp_path,generated_complete_pair,kind):
    import copy,json,shutil
    from c104_artifacts import canonical
    from c107_independent_fixtures import reseal
    from postcheck_c109_parameter_context import prepare_context
    from postcheck_c109_parameter_run import qualification
    from postcheck_c109_parameter_audit import audit_role
    outputs,environment=generated_complete_pair;bad=tmp_path/'bad'
    shutil.copytree(outputs['author'],bad)
    events=[json.loads(s) for s in (bad/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']==('control_S5' if kind=='view' else 'S5-1'))
    path=bad/event['manifest'];manifest=json.loads(path.read_text())
    if kind=='view':manifest['views'].pop(next(iter(manifest['views'])))
    elif kind=='primary':
        result_path=bad/'result.json';result=json.loads(result_path.read_text())
        result['centres']['S5-1']['primary_screen']=not result['centres']['S5-1']['primary_screen']
        result_path.write_text(canonical(result))
    else:
        meta=manifest['views']['primary']['metadata']
        if kind=='requests':meta['model_requests']+=1
        elif kind=='policy_years':meta['policy_years']=[2022]
        else:meta['input_arrays']['calendar_sha256']='FOREIGN'
    path.write_text(canonical(manifest));reseal(bad)
    context=prepare_context(outputs['independent'],bad,tmp_path/'context',qualification(environment))
    with pytest.raises((ValueError,AssertionError,KeyError)):audit_role(context,'author')


def test_actual_route_denied_before_any_artifact_access(tmp_path):
    from postcheck_c109_parameter_run import run_postcheck
    with pytest.raises(PermissionError):
        run_postcheck('/DENIED_OWN','/DENIED_AUTHOR',tmp_path/'out',environment={},generated_only=False)
    assert not (tmp_path/'out').exists()


def test_outer_producer_binds_unchanged_native_and_new_matrices():
    from postcheck_c109_parameter_proof import bindings,TESTS
    from c109_independent_proof import bindings as native
    result=bindings()
    assert result['native']==native() and len(result['native']['code_sha256'])==140
    assert TESTS==('tests/diap/test_c109_research.py','tests/diap/test_postcheck_c109_parameter.py')
    assert TESTS[1] in result['overlay_sha256']
    assert set(result['combined_code_sha256'])==set(result['native']['code_sha256'])|set(result['overlay_sha256'])


def test_actual_source_copy_adapter_authority_mutant_is_detected(tmp_path):
    import importlib.util
    source=(BASE/'postcheck_c109_parameter_view.py').read_text()
    old="expected=integer(metadata['parameter'])";assert source.count(old)==1
    path=tmp_path/'mutant_adapter.py';path.write_text(source.replace(old,'expected=150000'))
    spec=importlib.util.spec_from_file_location('generated_mutant_adapter',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from c109_spec import parameter_for
    tables,metadata,bindings=adapter_case();metadata['parameter']=150000.
    with pytest.raises(ValueError):adapt(tables,metadata,bindings)
    logical,_=module.canonical_view(tables,metadata,'S5-3','author','primary',bindings,parameter_for)
    assert logical['campaigns'].parameter.iloc[0]==150000


def test_readonly_call_trap_rejects_strategy_without_patching(tmp_path):
    from postcheck_c109_parameter_calls import CallTrap
    path=tmp_path/'c109_execution.py';path.write_text('def execute():\n    return 7\n')
    scope={};exec(compile(path.read_text(),str(path),'exec'),scope)
    trap=CallTrap(tmp_path)
    try:
        trap.install()
        with pytest.raises(RuntimeError):scope['execute']()
    finally:trap.close()
    assert len(trap.calls)==1


def test_postcheck_rejects_writes_inside_original_output(tmp_path):
    from postcheck_c109_parameter_run import run_postcheck
    own=tmp_path/'own';author=tmp_path/'author';own.mkdir();author.mkdir()
    with pytest.raises(ValueError):
        run_postcheck(own,author,own/'forbidden',environment={})
    assert not (own/'forbidden').exists()


@pytest.mark.parametrize('alias',['c_pokazateli','c_stress'])
def test_original_logical_alias_rejects_wrong_approved_stdlib_origin_B1(tmp_path,alias):
    import json,subprocess
    from postcheck_c109_parameter_fixtures import context_pair
    from postcheck_c109_parameter_context import canonical
    context=context_pair(tmp_path)
    assert any(Path(name).stem==alias for name in context['roles']['author']['code_sha256'])
    argument=tmp_path/'context_B1.json';argument.write_text(canonical(context))
    code="""import json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_text());sys.path.insert(0,c['overlay'])
from postcheck_c109_parameter_packages import initialize,module_audit
initialize(c)
import fractions,types
m=types.ModuleType(sys.argv[2]);m.__file__=fractions.__file__
sys.modules[sys.argv[2]]=m
module_audit(c)
print('WRONG_ORIGINAL_ALIAS_ACCEPTED',sys.argv[2],m.__file__)
"""
    result=subprocess.run([sys.executable,'-I','-B','-S','-c',code,str(argument),alias],
        capture_output=True,text=True,cwd=tmp_path)
    assert result.returncode!=0,'Original logical name accepted stdlib fractions origin: '+result.stdout+result.stderr


@pytest.mark.parametrize('which',['code_sha256','contract_sha256'])
@pytest.mark.parametrize('form',['absolute','traversal'])
def test_logical_map_key_rejected_before_any_outside_write_B2(tmp_path,which,form):
    import json
    from postcheck_c109_parameter_fixtures import synthetic_original,source_maps
    from postcheck_c109_parameter_context import canonical,sha,inventory,prepare_context
    from postcheck_c109_parameter_run import qualification
    native=source_maps();own=synthetic_original(tmp_path/'own',native)
    author=synthetic_original(tmp_path/'author',native)
    sentinel=own/'sentinel.py';sentinel.write_text('ORIGINAL_GENERATED_SENTINEL\n')
    malicious=str(sentinel.resolve()) if form=='absolute' else '../../own/sentinel.py'
    old=next(iter(native[which]))
    for root in (own,author):
        path=root/'provenance.json';record=json.loads(path.read_text());p=record['provenance']
        p[which][malicious]=p[which].pop(old)
        auth=p['authorization'];auth['synthetic'][which][malicious]=auth['synthetic'][which].pop(old)
        auth_path=root/'sources/authorization.json';auth_path.write_text(canonical(auth))
        event=json.loads((root/'lifecycle.jsonl').read_text())
        event['artifacts'][malicious]=event['artifacts'].pop(old)
        event['artifacts']['synthetic_proof']['sha256']=sha(auth_path)
        path.write_text(canonical(record));(root/'lifecycle.jsonl').write_text(canonical(event)+'\n')
    before=inventory(own);target=tmp_path/'attempt_context'
    with pytest.raises(ValueError):
        prepare_context(own,author,target,qualification(native['environment']))
    assert inventory(own)==before,'Rejected metadata changed ORIGINAL generated OUT before failure'
    assert sentinel.read_text()=='ORIGINAL_GENERATED_SENTINEL\n'
    assert not target.exists(),'Malformed logical map must fail before context mkdir/copy'


@pytest.mark.parametrize('bad',['vhody','oborot','komissiya','missing_day'])
def test_daily_paper_totals_from_independent_fills(bad):
    from postcheck_c109_parameter_compare import compare_paper_days
    dates=pd.date_range('2015-01-05',periods=3)
    days=pd.DataFrame(dict(sample_id='closed',den=dates,net=[.01,.02,.03]))
    reported=days.assign(vhody=[1,0,0],oborot=[1.,0.,1.],komissiya=[.0005,0.,.0005])
    ledger=pd.DataFrame(dict(sample_id=['closed','closed','open'],
        timestamp=dates[[0,2,2]]+pd.Timedelta(hours=12),delta_x=[1.,-1.,1.],fee=.0005))
    papers=pd.DataFrame(dict(sample_id=['closed','open'],status=['complete','unfinished']))
    independent=dict(paper_days=days,paper_ledger=ledger,paper_campaigns=papers)
    author=dict(paper_days=reported)
    compare_paper_days(author,independent)
    if bad=='missing_day':
        independent['paper_days']=days.iloc[:-1]
        author['paper_days']=reported.iloc[:-1]
    else:
        reported.loc[2,bad]+=1 if bad=='vhody' else 3e-12
    with pytest.raises((AssertionError,ValueError)):
        compare_paper_days(author,independent)
