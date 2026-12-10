"""Pure R_ONLY matrix. Every FD/data/cache belongs to synthetic tmp fixtures."""
import copy
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'docs/plany/diap/krugi'
sys.path.insert(0,str(BASE))
import s5_1734_r_only_features as F
import s5_1734_r_only_engine as E
import s5_1734_r_only_money as M


def module(suffix):
    return importlib.import_module('s5_1734_r_'+suffix)


def route(path):
    IO=module('io');path=path.resolve()
    return dict(alias=str(path),target=str(path),identity=IO.identity(path.stat()))


def child_op():
    doc=json.loads((ROOT/'data/run/diap_s5_1734_frozen_prepare_03/descriptors.json').read_text())
    op={k:v for k,v in doc['base'].items() if k not in ('portfel','razmer')}
    op['razmer']=1.
    return op


def test_own_known_money_gap_dividend_partial_fee():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2015-01-02 11:00','2015-01-02 11:10','2015-01-02 11:20','2015-01-05 10:00','2015-01-05 10:10']),
        'open':[100.,100.,110.,133.1,146.41],'close':[100.,110.,121.,146.41,146.41],
        'div':[0.,0.,0.,.1,0.]})
    result=M.book(b,[0,1/3,2/3,1/3,0],'T')
    expected=2*np.log(1.1)+(2/3)*.87*.1-.0005*4/3
    assert result['dni'].net.sum()==pytest.approx(expected)
    assert result['dni'].komissiya.sum()==pytest.approx(.0005*4/3)
    assert len(result['sdelki'])==1 and result['sdelki'].rezultat.sum()==pytest.approx(expected)


def test_own20_weighted_child_book_netting_and_w5():
    times=pd.date_range('2015-01-02 11:00',periods=5,freq='10min')
    b=pd.DataFrame(dict(vremya=times,open=10.,close=10.))
    paths=[{'T':np.array([0.,1.,1.,0.,0.])} for _ in range(10)]
    paths +=[{'T':np.array([0.,0.,0.,1.,0.])} for _ in range(10)]
    result=M.weighted_children({'T':b},paths)
    np.testing.assert_allclose(result['positions']['T'],[0,.37,.37,.37,0],rtol=0,atol=1e-15)
    assert len(result['sdelki'])==20
    assert result['sdelki'].ves.iloc[0]==pytest.approx(.74/20)
    assert result['reconciliation']['netting_saving']==pytest.approx(.00037)
    _,n=M.without_best(result['dni'],result['sdelki'],('2015-01-01','2021-12-31'))
    assert n==1


def test_own_relative_row_uses_available_others_not_always16():
    grid=pd.date_range('2015-01-02 10:00',periods=3,freq='10min')
    market={'setka':grid,'bumagi':['A','B','C'],'bary':{
        'A':pd.DataFrame({'vremya':grid,'close':[100.,100.,100.]}),
        'B':pd.DataFrame({'vremya':grid[:2],'close':[50.,55.]}),
        'C':pd.DataFrame({'vremya':grid,'close':[10.,10.,20.]})}}
    rows,trace=F.relative_rows(market)
    np.testing.assert_allclose(rows['A'],np.log(100)-np.array([0.,np.log(1.1)/2,np.log(1.1)/2+np.log(2)]))
    np.testing.assert_array_equal(trace['A']['observed_other_count'],[0,2,1])
    corrupt=copy.deepcopy(market);corrupt['bary']['A'].loc[2,'close']*=1000;corrupt['bary']['C'].loc[2,'close']*=.001
    second,_=F.relative_rows(corrupt)
    for t in rows:np.testing.assert_array_equal(rows[t][:2],second[t][:2])


def test_own_selection_is_past_only_and_incomplete_six_months_allow_all():
    calendar=pd.date_range('2014-01-02','2014-08-03',freq='D')
    net=pd.DataFrame({'A':.01,'B':-.01},index=calendar)
    settings=dict(shag='mesyac',min_mes=6,okno_mes=None,porog=0.)
    result,_=F.past_admission(net,calendar,settings)
    assert result.loc['2014-07-01'].all() # Jan2 > Jan1: insufficient six calendar months
    assert result.loc['2014-08-01','A'] and not result.loc['2014-08-01','B']
    corrupt=net.copy();corrupt.loc['2014-08-01':]*=-10000
    second,_=F.past_admission(corrupt,calendar,settings)
    pd.testing.assert_frame_equal(result,second)


def test_own_delayed_next_day_entry_after_deadline_holds_one_bar():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2015-01-02 11:00','2015-01-02 11:10','2015-01-05 10:40','2015-01-05 11:00'])})
    op=child_op();op['vhod_s']='18:30'
    p,codes=E.core_execute(b,[True,False,False,False],op)
    np.testing.assert_array_equal(p,[0,0,1,0]);assert codes[2]==1


def test_own_undelayed_cross_day_entry_counts_from_actual_entry_day():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2015-01-02 11:00','2015-01-05 10:40','2015-01-05 11:00','2015-01-06 10:30'])})
    op=child_op();op['vhod_s']='18:30'
    p,_=E.core_execute(b,[True,False,False,False],op)
    np.testing.assert_array_equal(p,[0,1,1,0])


def test_own_growth_postreducer_does_not_resimulate_entries():
    times=pd.to_datetime(['2015-01-02 18:30','2015-01-05 10:00','2015-01-05 10:10','2015-01-05 10:20','2015-01-05 10:30'])
    b=pd.DataFrame({'vremya':times,'open':[1.,1.,1.,1.,1.],'close':[1.,.9,1.1,1.,1.]})
    p,k=E.growth_exit(b,np.array([1.,1.,1.,1.,0.]),np.array([0,0,0,1,0]),dict(s='10:00',do='10:30'))
    np.testing.assert_array_equal(p,[1,1,1,0,0]);assert k[2]==9 and k[3]==0
    changed=b.copy();changed.loc[2:,'close']=[.5,.4,999.]
    future,_=E.growth_exit(changed,np.array([1.,1.,1.,1.,0.]),np.array([0,0,0,1,0]),dict(s='10:00',do='10:30'))
    np.testing.assert_array_equal(p[:2],future[:2])


def test_own_unsupported_fields_fail_closed():
    op=child_op();op['unknown_signal']='magic'
    with pytest.raises(ValueError):E.validate_child(op)
    op=child_op();op['stop_atr']=2.
    with pytest.raises(ValueError):E.validate_child(op)


def test_fd_reads_twice_from_same_open_inode_no_path_reopen(tmp_path,monkeypatch):
    IO=module('io');source=tmp_path/'source';source.write_bytes(b'known selected bytes')
    r=route(source);opened=[];original=IO.os.open
    def tracked(path,flags,*a,**kw):opened.append((Path(path),flags));return original(path,flags,*a,**kw)
    monkeypatch.setattr(IO.os,'open',tracked);inodes=[]
    def decode(stream):inodes.append(os.fstat(stream.fileno()).st_ino);return stream.read()
    selected,evidence=IO.read_consistent(r,decode)
    assert selected==b'known selected bytes' and len(opened)==1 and len(inodes)==2
    assert inodes==[r['identity']['ino']]*2
    assert opened[0][1]&os.O_NOFOLLOW and evidence['selected_sha256']==evidence['selected_recheck_sha256']


def test_fd_wrong_identity_denied_before_decoder(tmp_path):
    IO=module('io');source=tmp_path/'source';source.write_bytes(b'known')
    r=route(source);r['identity']['ino']+=1
    def forbidden(stream):raise AssertionError('content read after identity failure')
    with pytest.raises(ValueError):IO.read_consistent(r,forbidden)


def test_fd_repoint_between_check_and_open_never_reads_foreign_body(tmp_path,monkeypatch):
    IO=module('io');a=tmp_path/'approved';b=tmp_path/'foreign'
    a.write_bytes(b'approved');b.write_bytes(b'foreign')
    r=route(a);original=IO.os.open
    monkeypatch.setattr(IO.os,'open',lambda path,flags:original(b,flags))
    def forbidden(stream):raise AssertionError('foreign content decoded')
    with pytest.raises(ValueError):IO.read_consistent(r,forbidden)


def test_fd_repoint_after_open_does_not_switch_content_and_fails_postcheck(tmp_path):
    IO=module('io');source=tmp_path/'source';source.write_bytes(b'approved');r=route(source);seen=[]
    def decoder(stream):
        seen.append(stream.read())
        if len(seen)==1:
            replacement=tmp_path/'replacement';replacement.write_bytes(b'foreign')
            os.replace(replacement,source)
        return seen[-1]
    with pytest.raises(ValueError):IO.read_consistent(r,decoder)
    assert seen==[b'approved',b'approved']


def test_fd_selected_content_mutation_is_rejected(tmp_path):
    IO=module('io');source=tmp_path/'source';source.write_bytes(b'initial');r=route(source);count=[]
    def decoder(stream):
        selected=stream.read();count.append(selected)
        if len(count)==1:source.write_bytes(b'changed')
        return selected
    with pytest.raises(ValueError):IO.read_consistent(r,decoder)
    assert count==[b'initial',b'changed']


def test_fd_busy_shared_lease_fails_before_read(tmp_path,monkeypatch):
    IO=module('io');source=tmp_path/'source';source.write_bytes(b'initial')
    def busy(*a):raise BlockingIOError('synthetic conflicting source lease')
    monkeypatch.setattr(IO.fcntl,'flock',busy)
    with pytest.raises(BlockingIOError):IO.read_consistent(route(source),lambda f:f.read())


def test_dividends_numeric_flag_duplicates_future_dps_mapping(tmp_path):
    IO=module('io');source=tmp_path/'dividend.csv'
    source.write_text('ticker,last_cum_date,dps_v_cenah,godna_korr,dps_rub\nT,2021-01-01,2,1.0,999\nT,2021-01-01,3,1,999\nT,2030-01-01,FUTURE_BAD,1,999\nT,2020-01-01,4,0,999\n')
    d,e=IO.read_dividends(route(source),'2021-12-30')
    assert list(d.columns)==['ticker','last_cum','dps']
    assert list(d.dps)==[2.,3.] and list(d.ticker)==['T','T']
    assert d.last_cum.max()==pd.Timestamp('2021-01-01') and e['decodes']==2


@pytest.mark.parametrize('which',['prices','index','dividends','rate'])
def test_future_end_rejected_before_fd_open(tmp_path,monkeypatch,which):
    IO=module('io');calls=[]
    monkeypatch.setattr(IO,'read_consistent',lambda *a,**kw:calls.append('forbidden'))
    with pytest.raises(PermissionError):
        if which=='prices':IO.read_prices({},'T','2022-01-01',None)
        elif which=='index':IO.read_index({},'2022-01-01',None)
        elif which=='dividends':IO.read_dividends({},'2022-01-01')
        else:IO.read_rate({}, {},'2022-01-01',None)
    assert not calls


def test_existing_header_only_ledger_is_not_duplicated(tmp_path):
    import csv
    A=module('artifacts');ledger=tmp_path/'ledger.csv'
    with ledger.open('w',newline='') as stream:csv.writer(stream).writerow(A.HEADER)
    A.record_start(ledger,'base','attempt','run')
    with ledger.open(newline='') as stream:rows=list(csv.reader(stream))
    assert len(rows)==2 and rows[0]==A.HEADER and rows[1][0]=='1'


@pytest.mark.parametrize('error',[ValueError('bad callback'),KeyboardInterrupt('stop'),SystemExit(3)])
def test_durable_start_before_callback_exactly_one_terminal(tmp_path,error):
    A=module('artifacts');out=tmp_path/'run';out.mkdir();ledger=tmp_path/'ledger.csv'
    def callback():
        rows=[json.loads(s) for s in (out/'outcomes.jsonl').read_text().splitlines()]
        assert len(rows)==1 and rows[0]['event']=='START' and 'attempt_id=' in ledger.read_text()
        raise error
    result=A.evaluate('base',callback,lambda x:None,out,ledger,'run')
    rows=[json.loads(s) for s in (out/'outcomes.jsonl').read_text().splitlines()]
    expected='ERROR' if isinstance(error,ValueError) else 'INTERRUPTED'
    assert [r['event'] for r in rows]==['START',expected]
    assert result['event']==expected and rows[0]['attempt_id']==rows[1]['attempt_id']


def test_baseline_equivalence_is_before_single_terminal(tmp_path):
    A=module('artifacts');out=tmp_path/'run';out.mkdir()
    def no_equivalence(values):raise A.EquivalenceError('baseline mismatch')
    result=A.evaluate('base',lambda:dict(p=np.array([0.,1.])),lambda x:dict(net=1.),
        out,tmp_path/'ledger','run',baseline_check=no_equivalence)
    assert result['event']=='ERROR' and result['subtype']=='EQUIVALENCE'
    rows=[json.loads(s)['event'] for s in (out/'outcomes.jsonl').read_text().splitlines()]
    assert rows==['START','ERROR'] and not (out/'base/manifest.json').exists()


def test_success_immutable_output_before_second_callback(tmp_path):
    A=module('artifacts');out=tmp_path/'run';out.mkdir();ledger=tmp_path/'ledger'
    first=A.evaluate('base',lambda:dict(p=np.array([0.,1.])),lambda x:dict(net=1.),out,ledger,'run')
    hashes={p.name:A.sha_file(p) for p in (out/'base').iterdir()};calls=[]
    with pytest.raises(FileExistsError):
        A.evaluate('base',lambda:calls.append('forbidden'),lambda x:x,out,ledger,'run')
    assert not calls and hashes=={p.name:A.sha_file(p) for p in (out/'base').iterdir()}
    assert first['event']=='SUCCESS'


def test_saved_success_missing_manifest_fails_closed(tmp_path):
    A=module('artifacts');out=tmp_path/'run';out.mkdir()
    record=A.evaluate('base',lambda:dict(p=np.array([0.,1.])),lambda x:dict(net=1.),out,tmp_path/'ledger','run')
    A.durable_json(out/'result.json',dict(records={'base':record},run_id='run',actual_calls=1,not_run=[f'{i:02d}' for i in range(1,22)]))
    assert A.verify_artifacts(out)['actual_calls']==1
    (out/'base/manifest.json').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):A.verify_artifacts(out)


@pytest.mark.parametrize('override',[{'NUMBA_DISABLE_JIT':'1'},{'NUMBA_CPU_NAME':'generic'},{'NUMBA_NUM_THREADS':'1'}])
def test_unapproved_numba_environment_rejected_before_cache(tmp_path,override):
    R=module('runtime');cache=tmp_path/'cache'
    with pytest.raises(ValueError):R.configure_numba(cache,'COLD',environ=override)
    assert not cache.exists()


def test_cold_cache_fresh_warm_exact_hashed_synthetic_output(tmp_path):
    R=module('runtime');cache=tmp_path/'cache';context=dict(fixture_sha256='syntheticfixture')
    cold=R.configure_numba(cache,'COLD',environ={},context=context)
    with pytest.raises(FileExistsError):R.configure_numba(cache,'R_ONLY',environ={},context=context)
    (cache/'known.nbc').write_bytes(b'synthetic cache evidence')
    proof=dict(phase='COLD',synthetic=True,cache=cold['cache'],context=cold['context'],files=R.cache_files(cache))
    warm=R.configure_numba(cache,'SYNTHETIC_WARM',proof,environ={},context=context)
    assert warm['initial_files']==proof['files']
    (cache/'known.nbc').write_bytes(b'mutated cache')
    with pytest.raises(ValueError):R.configure_numba(cache,'SYNTHETIC_WARM',proof,environ={},context=context)


@pytest.mark.parametrize('mutation',['market','source','fixture','versions'])
def test_warm_cache_cannot_accept_market_or_changed_context(tmp_path,mutation):
    R=module('runtime');cache=tmp_path/'cache';cold=R.configure_numba(cache,'COLD',environ={},context={'source':'abc','fixture_sha256':'abc'})
    proof=dict(phase='COLD',synthetic=True,cache=cold['cache'],context=copy.deepcopy(cold['context']),files={})
    if mutation=='market':proof['synthetic']=False
    elif mutation=='source':proof['context']['source']='changed'
    elif mutation=='fixture':proof['context']['fixture_sha256']='changed'
    else:proof['context']['versions']['numba']='changed'
    with pytest.raises(ValueError):R.configure_numba(cache,'SYNTHETIC_WARM',proof,environ={},context={'source':'abc','fixture_sha256':'abc'})


def test_fresh_native_collector_and_own22_subset_synthetic_equivalence(tmp_path):
    import subprocess,tempfile
    tmp_path=Path(tempfile.mkdtemp(prefix='diap_s5_1734_R_pure_')).resolve()
    answer=tmp_path/'answer.json'
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_r_only_synthetic.py'),
        str(tmp_path/'worker'),str(ROOT/'data/run/diap_s5_1734_frozen_prepare_03'),str(answer)],
        capture_output=True,text=True,timeout=600)
    assert result.returncode==0,str(tmp_path)+' '+result.stderr[-14000:]
    values=json.loads(answer.read_text())
    assert len(values['results'])==22 and all(r['children']==20 for r in values['results'])
    assert values['results'][0]['trades']>0
    for key in ('past_excluded','mixed_admission_periods','growth_changed_bars','relative_nonidentity','fractional_bars','netting_saving'):
        assert any(r['activation'][key]>1e-12 for r in values['results']),(key,str(tmp_path),[r['activation'] for r in values['results']])
    assert values['mutations']==dict(native_fee_detected=True,aggregate_weight_detected=True)
    assert values['cold_proof']['synthetic'] is True and values['cold_proof']['phase']=='COLD'
    assert any(p.endswith('.nbc') for p in values['cold_proof']['files'])
    warm=tmp_path/'warm.json'
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_r_only_synthetic.py'),'--warm',
        str(tmp_path/'worker'),str(ROOT/'data/run/diap_s5_1734_frozen_prepare_03'),str(answer),str(warm)],
        capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stderr[-14000:]
    assert json.loads(warm.read_text())['warm_exact'] is True


def config_fixture():
    return module('only_fixtures').config_fixture()


def test_exact22_descriptor_closed_fields_and_fixed_metadata_without_market():
    O=module('only');config=config_fixture();O.validate_config(config)
    assert len(config['descriptors'])==22 and config['size']==.74 and config['K']==20
    assert not Path(config['out']).exists()
    for descriptor in config['descriptors']:
        own=descriptor['opisanie']
        for override in own['portfel']:
            op={k:v for k,v in own.items() if k not in ('portfel','razmer')};op.update(override)
            op['razmer']=1.;E.validate_child(op)


@pytest.mark.parametrize('mutation',['Vfield','Vmode','end','size','K','reorder','route','window','source'])
def test_config_mutations_deny_without_inputs(tmp_path,mutation):
    O=module('only');config=config_fixture()
    if mutation=='Vfield':config['V_permission']=True
    elif mutation=='Vmode':config['permitted_rezhim']='proverka'
    elif mutation=='end':config['end']='2022-01-01'
    elif mutation=='size':config['size']=.75
    elif mutation=='K':config['K']=19
    elif mutation=='reorder':config['descriptors'].reverse()
    elif mutation=='route':config['routes']['M10_IRAO']['target']=str(tmp_path/'foreign.parquet')
    elif mutation=='window':config['windows']['R'][0]='2014-01-01'
    else:config['source_sha256']['forged']='00'
    with pytest.raises((ValueError,PermissionError)):O.validate_config(config)
    assert not Path(config['out']).exists()


@pytest.mark.parametrize('mode',['healthy','baseline_fail','leaf_error','interrupt'])
def test_scheduler_exact22_or_explicit_not_run_no_extra_financial_calls(tmp_path,monkeypatch,mode):
    O=module('only');A=module('artifacts');C=module('collector');out=tmp_path/'out';out.mkdir();calls=[]
    descriptors=[dict(id=name,opisanie=dict(id=name)) for name in O.IDS]
    def collect(market,description,native):
        name=description['id'];calls.append(name)
        if name=='01' and mode=='leaf_error':raise ValueError('synthetic financial error')
        if name=='01' and mode=='interrupt':raise KeyboardInterrupt('synthetic interruption')
        return dict(positions={'T':np.array([0.,1.])})
    def check(values,baseline,native):
        if mode=='baseline_fail':raise A.EquivalenceError('baseline mismatch')
    monkeypatch.setattr(C,'collect',collect);monkeypatch.setattr(C,'metrics',lambda *a:dict(net=1.))
    monkeypatch.setattr(C,'irao_carry',lambda *a:dict(status='synthetic'))
    monkeypatch.setattr(C,'feature_trace',lambda *a:dict(namespace='synthetic',money_reruns=0))
    monkeypatch.setattr(O,'check_baseline',check)
    # Scheduler unit fixture bypasses only already-separate source/path preflight.
    monkeypatch.setattr(module('runtime'),'audit_imports',lambda *a:None)
    monkeypatch.setattr(module('io'),'validate_genuine_paths',lambda *a:None)
    native=SimpleNamespace(runtime_root='synthetic',runtime_snapshot={})
    result=O.run_schedule(dict(descriptors=descriptors,run_id='fixture'),{},native,out,tmp_path/'ledger',{})
    n=1 if mode=='baseline_fail' else 2 if mode=='interrupt' else 22
    assert calls==list(O.IDS[:n]) and result['actual_calls']==n
    assert result['not_run']==list(O.IDS[n:]) and result['new_hypotheses']==0 and not result['V_permission']
    rows=[json.loads(s) for s in (out/'outcomes.jsonl').read_text().splitlines()]
    assert len(rows)==2*n and len({r['attempt_id'] for r in rows})==n
    assert A.verify_artifacts(out)['actual_calls']==n


@pytest.mark.parametrize('mutation',['none','authority','config','cache','phase','context','environment','files','extra'])
def test_worker_request_exact_parent_cache_crossbindings(tmp_path,mutation):
    O=module('only');R=module('runtime');out=tmp_path/'out';cache=out/'cache/numba';cache.mkdir(parents=True)
    config=dict(out=str(out),cache_context={'fixture_sha256':'pinned'})
    authority=dict(scope='R_ONLY',sha256='parent-trust-anchor')
    context=dict(R.context_defaults(),**config['cache_context'])
    request=dict(config=copy.deepcopy(config),authority=copy.deepcopy(authority),snapshot={},
        cache=dict(cache=str(cache.resolve()),phase='R_ONLY',context=context,
            numba_env=dict(NUMBA_CACHE_DIR=str(cache.resolve()),NUMBA_DISABLE_JIT='0'),initial_files={}))
    if mutation=='authority':request['authority']['sha256']='forged'
    elif mutation=='config':request['config']['cache_context']['fixture_sha256']='forged'
    elif mutation=='cache':request['cache']['cache']=str(tmp_path/'other')
    elif mutation=='phase':request['cache']['phase']='SYNTHETIC_WARM'
    elif mutation=='context':request['cache']['context']['fixture_sha256']='forged'
    elif mutation=='environment':request['cache']['numba_env']['NUMBA_DISABLE_JIT']='1'
    elif mutation=='files':(cache/'unexpected.nbc').write_bytes(b'not fresh')
    elif mutation=='extra':request['V_permission']=True
    if mutation=='none':assert O.validate_request(request,config,authority)==request
    else:
        with pytest.raises((ValueError,PermissionError)):O.validate_request(request,config,authority)


@pytest.mark.parametrize('mutation',['missing_record','duplicate_start','record_attempt','manifest_attempt','omitted_hash'])
def test_saved_evidence_crossbindings_cannot_be_forged(tmp_path,mutation):
    A=module('artifacts');out=tmp_path/'run';out.mkdir()
    record=A.evaluate('base',lambda:dict(p=np.array([0.,1.])),lambda x:dict(net=1.),out,tmp_path/'ledger','run')
    result=dict(records={'base':record},run_id='run',actual_calls=1,not_run=[f'{i:02d}' for i in range(1,22)])
    if mutation=='missing_record':result['records']={}
    elif mutation=='record_attempt':result['records']['base']['attempt_id']='forged'
    elif mutation=='omitted_hash':
        path=out/'base/manifest.json';manifest=json.loads(path.read_text());manifest['artifacts']={}
        path.write_text(json.dumps(manifest))
    elif mutation=='manifest_attempt':
        path=out/'base/manifest.json';manifest=json.loads(path.read_text());manifest['attempt_id']='forged'
        path.write_text(json.dumps(manifest))
    else:
        path=out/'outcomes.jsonl';rows=path.read_text().splitlines();path.write_text(rows[0]+'\n'+'\n'.join(rows)+'\n')
    A.durable_json(out/'result.json',result)
    with pytest.raises((ValueError,KeyError)):A.verify_artifacts(out)


def test_actual_same_bar_execution_mutation_is_caught(monkeypatch):
    original=E.core_execute
    def wrong(b,events,op,admission=None):
        p,c=original(b,events,op,admission);return np.r_[p[1:],0.],c
    monkeypatch.setattr(E,'core_execute',wrong)
    with pytest.raises(AssertionError):test_own_delayed_next_day_entry_after_deadline_holds_one_bar()


def test_actual_partial_fee_mutation_is_caught(monkeypatch):
    original=M.book
    monkeypatch.setattr(M,'book',lambda b,p,ticker,commission=.0005:original(b,p,ticker,0.))
    with pytest.raises(AssertionError):test_own_known_money_gap_dividend_partial_fee()


def test_actual_fixed16_relative_denominator_mutation_is_caught(monkeypatch):
    original=F.relative_rows
    def wrong(market):
        rows,trace=original(market)
        for ticker,b in market['bary'].items():
            at=market['setka'].get_indexer(b.vremya)
            rows[ticker]=np.log(b.close.to_numpy())-trace[ticker]['index'][at]/16
        return rows,trace
    monkeypatch.setattr(F,'relative_rows',wrong)
    with pytest.raises(AssertionError):test_own_relative_row_uses_available_others_not_always16()


def test_current_daily_future_prices_do_not_enter_past_features():
    days=pd.bdate_range('2014-01-02',periods=24)
    times=pd.DatetimeIndex([d+pd.Timedelta(hours=h) for d in days for h in (10,18)])
    b=pd.DataFrame(dict(vremya=times,open=10.,high=11.,low=9.,close=10.,volume=100.))
    first=F.daily_features(b);changed=b.copy()
    changed.loc[len(b)-1,['high','close','volume']]=[99999.,99999.,99999.]
    second=F.daily_features(changed)
    pd.testing.assert_frame_equal(first[['R2','R3','atr','average_volume']],second[['R2','R3','atr','average_volume']])
    assert first.R2.iloc[-1]==12. and first.R3.iloc[-1]==13.


@pytest.mark.parametrize('bad',['dividends','index','rate','explicit_empty_dividends'])
def test_load_market_never_uses_native_none_fallback(tmp_path,monkeypatch,bad):
    import hashlib
    IO=module('io');calls=[]
    times=pd.to_datetime(['2021-12-29 10:00','2021-12-30 10:00'])
    bars=pd.DataFrame(dict(ticker='T',vremya=times,open=10.,high=11.,low=9.,close=10.,volume=100.))
    days=pd.Series([10.,10.],index=times.normalize());intraday=pd.Series([10.,10.],index=times)
    empty=pd.DataFrame({'ticker':pd.Series(dtype=str),'last_cum':pd.Series(dtype='datetime64[ns]'),'dps':pd.Series(dtype=float)})
    monkeypatch.setattr(IO,'validate_genuine_paths',lambda *a:None)
    monkeypatch.setattr(IO,'read_prices',lambda *a:(bars,{}))
    monkeypatch.setattr(IO,'read_index',lambda *a:({'days':days,'intraday':None if bad=='index' else intraday},{}))
    monkeypatch.setattr(IO,'read_dividends',lambda *a:(None if bad=='dividends' else empty,{}))
    monkeypatch.setattr(IO,'read_rate',lambda *a:(None if bad=='rate' else days,{}))
    monkeypatch.setattr(IO,'read_consistent',lambda *a:(b'synthetic goals',{}))
    def assemble(*a,**kw):calls.append(kw);return dict(synthetic=True)
    native=SimpleNamespace(D=SimpleNamespace(BUMAGI=['T'],sobrat_rynok=assemble))
    config=dict(stage='R_ONLY',end='2021-12-30',permitted_rezhim='razrabotka',tf='M10',tickers=['T'],
        routes={k:{} for k in ('M10_T','imoex','dividendy','stavka','stavka_cbr','goals')},
        goal_sha256=hashlib.sha256(b'synthetic goals').hexdigest())
    if bad=='explicit_empty_dividends':
        IO.load_market(config,native)
        assert len(calls)==1 and calls[0]['dividendy'] is empty and calls[0]['indeks'] is intraday
    else:
        with pytest.raises((ValueError,TypeError)):IO.load_market(config,native)
        assert not calls


@pytest.mark.parametrize('bad',[None,'2021-12-30 10:00','2021-12-30T00:00:00+03:00'])
def test_bound_requires_explicit_naive_day(bad):
    with pytest.raises((ValueError,PermissionError)):module('io').bound(bad)


def test_numba_config_yaml_rejected_before_cache(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path);(tmp_path/'.numba_config.yaml').write_text('disable_jit: 1\n')
    with pytest.raises(ValueError):module('runtime').configure_numba(tmp_path/'cache','COLD',environ={})
    assert not (tmp_path/'cache').exists()


def test_warm_cache_requires_real_directory(tmp_path):
    R=module('runtime');cache=tmp_path/'file';cache.write_bytes(b'')
    proof=dict(phase='COLD',synthetic=True,cache=str(cache.resolve()),context=R.context_defaults(),files={})
    with pytest.raises((ValueError,NotADirectoryError)):R.configure_numba(cache,'SYNTHETIC_WARM',proof,environ={})


def test_entry_imports_are_stdlib_only_in_fresh_isolated_python():
    import subprocess
    script="import sys,importlib;sys.path.insert(0,sys.argv[1]);[importlib.import_module('s5_1734_r_'+n) for n in ('only','io','runtime','collector','artifacts')];assert not {'numpy','pandas','pyarrow','numba'}&set(sys.modules)"
    result=subprocess.run([sys.executable,'-I','-B','-c',script,str(BASE)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('case',['claim','markers','phase','launch','worker'])
def test_phase_and_worker_claim_lifecycle(tmp_path,monkeypatch,case):
    module('only_fixtures').phase_case(tmp_path,monkeypatch,case)
