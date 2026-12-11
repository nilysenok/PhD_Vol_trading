"""Independent R22 plumbing checks. Pure tmp/metadata; no real market/authority."""
import copy
import csv
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'docs/plany/diap/krugi'
sys.path.insert(0,str(BASE))


def mod(name):
    return importlib.import_module('s5_1734_r_independent_'+name)


def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def config(live=True):
    old=importlib.import_module('s5_1734_r_only_fixtures')
    A=importlib.import_module('s5_1734_r_only');C=mod('contract')
    value=old.config_fixture();value['role']='independent'
    value['run_id']='independent_SYNTHETIC_NOT_EXECUTED'
    out=ROOT/'data/run/diap_s5_1734_R_independent_SYNTHETIC_NOT_CREATED'
    value['out']=str(out)
    value['ledger']=str(ROOT/'docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_independent_S5.csv')
    for key,relative in A.relative_inputs().items():
        value['routes'][key]['alias']=str(ROOT/relative if key=='goals' else out/'runtime'/relative)
    if live:value['source_sha256']=C.source_hashes()
    else:
        names=C.NEW_NAMES+C.REF_NAMES+A.SOURCE_NAMES
        value['source_sha256']={str((BASE/n).relative_to(ROOT)):'a'*64 for n in names}
    cold_path=BASE/'s5_1734_r_only_synthetic_proof.json';cold=json.loads(cold_path.read_text())['cold_proof']
    value['cache_context']=dict(effective={k:v for k,v in cold['compiler']['effective'].items() if k!='CACHE_DIR'},
        synthetic_proof_sha256=hashlib.sha256(cold_path.read_bytes()).hexdigest(),synthetic_fixture_sha256=cold['context']['fixture_sha256'])
    value['baseline']={k:'0.000000' for k in value['baseline']}
    return value


def goals():
    result={}
    with (ROOT/'docs/plany/diap/celi_chestnyj.csv').open() as stream:
        for row in csv.DictReader(stream):result.setdefault(row['strategiya'],{})[row['pokazatel']]=float(row['znachenie'])
    return result


def proof(cfg):
    return dict(schema=1,stage='R_ONLY',role='independent',run_id=cfg['run_id'],config_sha256=sha(cfg),
        source_sha256=copy.deepcopy(cfg['source_sha256']),descriptor_sha256=cfg['descriptor_sha256'],
        goal_sha256=cfg['goal_sha256'],goal_values=goals(),baseline_sha256=sha(cfg['baseline']),
        baseline_provenance=dict(path=str(ROOT/'docs/plany/diap/state/SYNTHETIC_R_BASELINE_NOT_CREATED.json'),
            sha256='b'*64,description_id='1734',fields=sorted(cfg['baseline'])),
        cache_context_sha256=sha(cfg['cache_context']),
        author_pass=dict(stage='R_ONLY',role='author',run_id='synthetic-author',
            out=str(ROOT/'data/run/diap_s5_1734_R_author_SYNTHETIC_NOT_CREATED'),result_sha256='c'*64,
            inputs_sha256='d'*64,actual_calls=22,status='ARTIFACT PASS',all_terminal='SUCCESS'),
        parent_check=dict(codeleaf_commit='e'*40,tests_sha256='f'*64,synthetic_log_sha256='1'*64,
            verdict_sha256='2'*64,status='PASS',source_sha256=copy.deepcopy(cfg['source_sha256'])),
        limitations=['frozen RAW IRAO direct and indirect unit-gap scope',
            'known 2014 key-rate effective-date limitation; no C105 patch'])


def approval(cfg,proof_sha):
    return dict(schema=1,issuer='parent',stage='R_ONLY',role='independent',run_id=cfg['run_id'],
        config_sha256=sha(cfg),allowed_ids=['base']+[f'{i:02d}' for i in range(1,22)],
        source_sha256=copy.deepcopy(cfg['source_sha256']),proof_sha256=proof_sha)


def test_frozen_reference_author_and_old82_bytes_unchanged():
    expected={
        's5_1734_r_only_independent.py':'b79d6d70ca8915f1356d6b93a5973445c111897291ffa66b5b20a7e1b0f029dd',
        's5_1734_r_only_features.py':'e4990e4ef04b93da215f71e9439408ca980e67f64cf1ee8373fddd3ce597f209',
        's5_1734_r_only_engine.py':'057297d8e49d16b4bcd46e1fe463af2ec6a375e6b8cadf826292b500f59840e1',
        's5_1734_r_only_money.py':'cea7c52d6bd6d5ca6762865b4ac6817a7db0a4d51a2ac438c23d3cd4c25c6953',
        's5_1734_r_only_metrics.py':'e650422bbc6589a87ae6ce8959d6775c96760a30f60658c88361d6561c4a4e3c',
        's5_1734_r_only.py':'747382c7d634270d3976e63caabe740ba764e7358f0589bbbfe831e5f65bd963',
        's5_1734_r_io.py':'6af11216e0b303136a46f8a3201bc55c2f39d45f7447a942b065fd539d380a5e',
        's5_1734_r_runtime.py':'8c1cc5d4dea7fb08648590f6e1d8db6b7ad6f31c8e28e48aae7de5f7ff009737',
        's5_1734_r_collector.py':'51dada4c61b7c592ae49074fa7868999b777bebd057e2e6d2d7553c25e93e120',
        's5_1734_r_artifacts.py':'797825efea4569a24fc7176090966f171cfdf1e422830455255ee6758a4ee315'}
    for name,value in expected.items():assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==value
    assert hashlib.sha256((ROOT/'tests/diap/test_s5_1734_r_only.py').read_bytes()).hexdigest()=='e10b13084c7b34cb17aab265576f389f6bac52dd0c6c74ad2899637e5f6c6acb'


def test_exact_independent_config_does_not_create_outputs():
    C=mod('contract');cfg=config();C.validate_config(cfg)
    assert len(cfg['source_sha256'])==16 and len(cfg['descriptors'])==22
    assert cfg['role']=='independent' and not Path(cfg['out']).exists()
    with pytest.raises(ValueError):importlib.import_module('s5_1734_r_only').validate_config(cfg)


@pytest.mark.parametrize('bad',['role','stage','end','size','K','window','ledger','out','source','reference','goal','order','descriptor','route','extra'])
def test_own_config_rejects_mutations_before_any_input(bad):
    C=mod('contract');cfg=config()
    if bad=='role':cfg['role']='author'
    elif bad=='stage':cfg['stage']='V'
    elif bad=='end':cfg['end']='2022-01-01'
    elif bad=='size':cfg['size']=.75
    elif bad=='K':cfg['K']=19
    elif bad=='window':cfg['windows']['R1'][1]='2018-12-30'
    elif bad=='ledger':cfg['ledger']=str(ROOT/'docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_S5.csv')
    elif bad=='out':cfg['out']=str(ROOT/'data/run/diap_s5_1734_R_author_SYNTHETIC')
    elif bad=='source':cfg['source_sha256'][next(iter(cfg['source_sha256']))]='bad'
    elif bad=='reference':cfg['source_sha256'].pop('docs/plany/diap/krugi/s5_1734_r_only_engine.py')
    elif bad=='goal':cfg['goal_sha256']='a'*64
    elif bad=='order':cfg['descriptors'].reverse()
    elif bad=='descriptor':cfg['descriptors'][1]['opisanie']['razmer']=.73
    elif bad=='route':cfg['routes']['M10_IRAO']['target']='/SYNTHETIC_FOREIGN_NOT_CREATED.parquet'
    else:cfg['V_permission']=True
    with pytest.raises((ValueError,PermissionError)):C.validate_config(cfg)
    assert not Path(cfg['out']).exists()


@pytest.mark.parametrize('bad',['none','role','stage','run','config','source','goals','baseline','cache','provenance','author_count','author_status','author_role','author_run_reuse','parent','limitations','extra'])
def test_proof_payload_exact_crossbindings(bad):
    C=mod('contract');cfg=config(False);p=proof(cfg)
    if bad=='role':p['role']='author'
    elif bad=='stage':p['stage']='V'
    elif bad=='run':p['run_id']='other'
    elif bad=='config':p['config_sha256']='0'*64
    elif bad=='source':p['source_sha256']['foreign']='0'*64
    elif bad=='goals':p['goal_values']['S5']['sharpe_ew']+=1
    elif bad=='baseline':p['baseline_sha256']='0'*64
    elif bad=='cache':p['cache_context_sha256']='0'*64
    elif bad=='provenance':p['baseline_provenance']['description_id']='1735'
    elif bad=='author_count':p['author_pass']['actual_calls']=21
    elif bad=='author_status':p['author_pass']['all_terminal']='ERROR'
    elif bad=='author_role':p['author_pass']['role']='independent'
    elif bad=='author_run_reuse':p['author_pass']['run_id']=cfg['run_id']
    elif bad=='parent':p['parent_check']['source_sha256']={}
    elif bad=='limitations':p['limitations']=[]
    elif bad=='extra':p['allow_V']=True
    if bad=='none':assert C.validate_proof(cfg,p)==p
    else:
        with pytest.raises((ValueError,PermissionError)):C.validate_proof(cfg,p)


@pytest.mark.parametrize('bad',['none','role','issuer','proof','config','ids','source','extra'])
def test_approval_is_independent_and_proof_bound(monkeypatch,bad):
    C=mod('contract');cfg=config(False);p=approval(cfg,'a'*64)
    monkeypatch.setattr(C,'source_hashes',lambda:cfg['source_sha256']) # isolated pure payload check
    if bad=='role':p['role']='author'
    elif bad=='issuer':p['issuer']='config'
    elif bad=='proof':p['proof_sha256']='b'*64
    elif bad=='config':p['config_sha256']='0'*64
    elif bad=='ids':p['allowed_ids'].reverse()
    elif bad=='source':p['source_sha256']={}
    elif bad=='extra':p['allow_V']=True
    if bad=='none':assert C.validate_approval(cfg,p,'a'*64)==p
    else:
        with pytest.raises((ValueError,PermissionError)):C.validate_approval(cfg,p,'a'*64)


def test_committed_content_sha_is_of_parsed_bytes_not_reopened_path(monkeypatch):
    C=mod('contract');path=ROOT/'docs/plany/diap/state/SYNTHETIC_NOT_CREATED_approval.json'
    old=b'{"payload":"old"}';new=b'{"payload":"new"}';expected=hashlib.sha256(new).hexdigest()
    original=Path.read_bytes
    monkeypatch.setattr(Path,'read_bytes',lambda p:old if p==path else original(p))
    monkeypatch.setattr(C,'sha_file',lambda p:expected)
    monkeypatch.setattr(C.subprocess,'check_output',lambda *a,**kw:old)
    monkeypatch.setattr(C.subprocess,'run',lambda *a,**kw:None)
    with pytest.raises(PermissionError):C.committed_json(path,expected,'a'*40)
    assert not path.exists()


def test_goal_csv_duplicate_identity_is_rejected():
    C=mod('contract');data=(ROOT/'docs/plany/diap/celi_chestnyj.csv').read_bytes()
    assert C.parse_goals(data)==goals()
    duplicate=data+b'\n'+data.splitlines()[1]+b'\n'
    with pytest.raises(ValueError):C.parse_goals(duplicate)


@pytest.mark.parametrize('bad',['none','sha','git_bytes','nonancestor','foreign','short_commit'])
def test_committed_json_external_sha_and_commit_bytes(monkeypatch,bad):
    C=mod('contract');path=ROOT/'docs/plany/diap/state/SYNTHETIC_NOT_CREATED_meta.json'
    data=b'{"synthetic":true}';expected=hashlib.sha256(data).hexdigest();commit='a'*40;calls=[]
    original=Path.read_bytes
    def read(p):
        if p==path:calls.append('read');return data
        return original(p)
    def git(command,**kw):calls.append('gitshow');return b'changed' if bad=='git_bytes' else data
    def ancestry(command,**kw):
        if bad=='nonancestor':raise subprocess.CalledProcessError(1,command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(Path,'read_bytes',read)
    monkeypatch.setattr(C.subprocess,'check_output',git);monkeypatch.setattr(C.subprocess,'run',ancestry)
    if bad=='sha':expected='0'*64
    elif bad=='foreign':path=Path('/SYNTHETIC_NOT_CREATED_meta.json')
    elif bad=='short_commit':commit='a'*8
    if bad=='none':
        payload,reference=C.committed_json(path,expected,commit)
        assert payload=={'synthetic':True} and reference['sha256']==expected and calls==['read','gitshow']
    else:
        with pytest.raises((ValueError,PermissionError,subprocess.CalledProcessError)):C.committed_json(path,expected,commit)
    assert not path.exists()


@pytest.mark.parametrize('bad',['none','approval_sha','proof_sha','proof_commit','approval_commit','approval_role','proof_role','branch'])
def test_full_authorize_reads_exact_external_committed_metadata(monkeypatch,bad):
    C=mod('contract');cfg=config();p=proof(cfg)
    if bad=='proof_role':p['role']='author'
    proof_bytes=json.dumps(p).encode();proof_sha=hashlib.sha256(proof_bytes).hexdigest()
    a=approval(cfg,proof_sha)
    if bad=='approval_role':a['role']='author'
    approval_bytes=json.dumps(a).encode();approval_sha=hashlib.sha256(approval_bytes).hexdigest()
    ppath=ROOT/'docs/plany/diap/state/SYNTHETIC_NOT_CREATED_proof.json'
    apath=ROOT/'docs/plany/diap/state/SYNTHETIC_NOT_CREATED_approval.json'
    files={ppath:proof_bytes,apath:approval_bytes};original=Path.read_bytes;read=[]
    frozen={str((BASE/n).relative_to(ROOT)):subprocess.check_output(['git','show',f'bfa50e5f2:{(BASE/n).relative_to(ROOT)}'],cwd=ROOT) for n in C.REF_NAMES+C.A.SOURCE_NAMES}
    def read_bytes(path):
        if path in files:read.append(path);return files[path]
        return original(path)
    def git(command,**kw):
        if command[1]=='show':
            spec=command[2];commit,relative=spec.split(':',1)
            if commit=='bfa50e5f2':return frozen[relative]
            if bad=='proof_commit' and commit=='3'*40:return b'changed proof'
            if bad=='approval_commit' and commit=='4'*40:return b'changed approval'
            return files[ROOT/relative]
        if command[1]=='rev-parse':return str(ROOT)+'\n'
        if command[1]=='branch':return ('wrong' if bad=='branch' else 'gl3-v-diap')+'\n'
        raise AssertionError('Unexpected git read')
    monkeypatch.setattr(Path,'read_bytes',read_bytes)
    monkeypatch.setattr(C.subprocess,'check_output',git)
    monkeypatch.setattr(C.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0))
    if bad=='proof_sha':proof_sha='0'*64
    if bad=='approval_sha':approval_sha='0'*64
    args=(cfg,apath,approval_sha,'4'*40,ppath,proof_sha,'3'*40)
    if bad=='none':
        value=C.authorize(*args);assert value['scope']=='R_ONLY' and value['role']=='independent'
        assert value['proof']['sha256']==proof_sha and value['approval']['sha256']==approval_sha
    else:
        with pytest.raises((ValueError,PermissionError)):C.authorize(*args)
    assert not ppath.exists() and not apath.exists()


def test_complete_local_source_map_and_stdlib_import_boundary():
    import ast
    C=mod('contract');values=C.source_hashes();assert len(values)==16
    for relative,expected in values.items():
        p=ROOT/relative;assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
        tree=ast.parse(p.read_text())
        for node in ast.walk(tree):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) else []
            for name in names:
                if name and name.startswith('s5_1734_'):
                    assert str((BASE/(name+'.py')).relative_to(ROOT)) in values,name
    script="import sys,importlib;sys.path.insert(0,sys.argv[1]);[importlib.import_module('s5_1734_r_independent_'+n) for n in ('contract','inputs','evidence','run')];assert not {'numpy','pandas','pyarrow','numba'}&set(sys.modules)"
    result=subprocess.run([sys.executable,'-I','-B','-c',script,str(BASE)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


@pytest.fixture(scope='module')
def own_archive():
    import tempfile
    folder=Path(tempfile.mkdtemp(prefix='diap_s5_1734_own_plumbing_')).resolve()
    answer=folder.parent/(folder.name+'_proof.json')
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_r_independent_check_fixtures.py'),str(folder),str(answer)],
        capture_output=True,text=True,timeout=480)
    assert result.returncode==0,str(folder)+' '+result.stderr[-18000:]
    values=json.loads(answer.read_text());values['proof_path']=str(answer)
    return values


def test_fresh_actual_FDs_raw_index_DPS_and_native_poison_callback(own_archive):
    values=own_archive;assert values['synthetic_only']
    assert values['input_check']==dict(pinned_FDs=22,raw_index=2,selected_DPS=3,selected_refs=22)
    assert values['callback_check']['native_financial_poison'] and values['callback_check']['netting']>0


@pytest.mark.parametrize('bad',['callback','metrics','baseline','interrupt','exit'])
def test_own_durable_START_and_single_terminal(tmp_path,bad):
    E=mod('evidence');A=importlib.import_module('s5_1734_r_artifacts');out=tmp_path/'out';out.mkdir();ledger=tmp_path/'own.csv'
    def callback():
        rows=[json.loads(s) for s in (out/'outcomes.jsonl').read_text().splitlines()]
        assert len(rows)==1 and rows[0]['event']=='START' and 'role=independent' in ledger.read_text()
        if bad=='callback':raise ValueError('bad callback')
        if bad=='interrupt':raise KeyboardInterrupt('stop')
        if bad=='exit':raise SystemExit(2)
        return {'tiny':np.array([0.,1.])}
    def metrics(result):
        if bad=='metrics':raise ValueError('bad metrics')
        return {'net':1.}
    def baseline(values):
        if bad=='baseline':raise A.EquivalenceError('baseline mismatch')
    result=E.evaluate('base',callback,metrics,out,ledger,'synthetic-own',baseline)
    expected='INTERRUPTED' if bad in ('interrupt','exit') else 'ERROR'
    rows=[json.loads(s) for s in (out/'outcomes.jsonl').read_text().splitlines()]
    assert [r['event'] for r in rows]==['START',expected] and result['event']==expected
    assert rows[0]['attempt_id']==rows[1]['attempt_id'] and 'traceback' in result
    assert len(list(csv.reader(ledger.open())))==2


@pytest.mark.parametrize('mode',['healthy','baseline','leaf_error','interrupt'])
def test_own_schedule_exact22_or_explicit_NOT_RUN(tmp_path,monkeypatch,mode):
    R=mod('run');A=importlib.import_module('s5_1734_r_only');P=importlib.import_module('s5_1734_r_artifacts')
    out=tmp_path/'out';out.mkdir();cfg=config();cfg['run_id']='own-schedule';calls=[]
    monkeypatch.setattr(importlib.import_module('s5_1734_r_runtime'),'audit_imports',lambda *a:None)
    monkeypatch.setattr(importlib.import_module('s5_1734_r_io'),'validate_genuine_paths',lambda *a:None)
    native=SimpleNamespace(runtime_root='synthetic',runtime_snapshot={})
    def callback(bundle,descriptor,native):
        name=descriptor['id'];calls.append((name,20))
        if name=='01' and mode=='leaf_error':raise ValueError('synthetic leaf')
        if name=='01' and mode=='interrupt':raise KeyboardInterrupt('stop')
        return {'tiny':np.array([0.,1.])}
    def check(values,baseline,native):
        if mode=='baseline':raise P.EquivalenceError('baseline mismatch')
    monkeypatch.setattr(A,'check_baseline',check)
    bundle=dict(input_proof={},selected_refs={})
    result=R.run_schedule(cfg,bundle,native,out,tmp_path/'own.csv',{},callback,lambda b,r:dict(net=1.))
    n=1 if mode=='baseline' else 2 if mode=='interrupt' else 22
    assert [x[0] for x in calls]==['base']+[f'{i:02d}' for i in range(1,n)]
    assert sum(x[1] for x in calls)==20*n and result['actual_calls']==n
    assert result['not_run']==[f'{i:02d}' for i in range(n,22)]
    assert result['role']=='independent' and not result['V_permission'] and result['new_hypotheses']==0
    assert P.verify_artifacts(out)['actual_calls']==n


@pytest.mark.parametrize('bad',['none','authority','config','cache','phase','context','environment','extra','nonempty'])
def test_own_request_binds_saved_config_authority_and_empty_cache(tmp_path,bad):
    R=mod('run');B=importlib.import_module('s5_1734_r_runtime');cache=tmp_path/'cache/numba';cache.mkdir(parents=True)
    cfg={'out':str(tmp_path),'role':'independent','cache_context':{'synthetic':'fixed'}};authority={'role':'independent'}
    request=dict(config=copy.deepcopy(cfg),authority=copy.deepcopy(authority),snapshot={},
        cache=dict(cache=str(cache.resolve()),phase='R_ONLY',context=dict(B.context_defaults(),synthetic='fixed'),
            numba_env=dict(NUMBA_CACHE_DIR=str(cache.resolve()),NUMBA_DISABLE_JIT='0'),initial_files={}))
    if bad=='authority':request['authority']['role']='author'
    elif bad=='config':request['config']['role']='author'
    elif bad=='cache':request['cache']['cache']=str(tmp_path/'other')
    elif bad=='phase':request['cache']['phase']='SYNTHETIC_WARM'
    elif bad=='context':request['cache']['context']['synthetic']='changed'
    elif bad=='environment':request['cache']['numba_env']['NUMBA_DISABLE_JIT']='1'
    elif bad=='extra':request['V_permission']=True
    elif bad=='nonempty':(cache/'unexpected.nbc').write_bytes(b'old')
    if bad=='none':assert R.validate_request(request,cfg,authority)==request
    else:
        with pytest.raises((ValueError,PermissionError)):R.validate_request(request,cfg,authority)


@pytest.mark.parametrize('bad',['empty','missing_effective','missing_proof','OPT','CPU','JIT','loop','extra'])
def test_cache_context_is_pinned_before_numerical_imports(bad):
    C=mod('contract');cfg=config()
    if bad=='empty':cfg['cache_context']={}
    elif bad=='missing_effective':cfg['cache_context'].pop('effective')
    elif bad=='missing_proof':cfg['cache_context'].pop('synthetic_proof_sha256')
    elif bad=='OPT':cfg['cache_context']['effective']['OPT']=0
    elif bad=='CPU':cfg['cache_context']['effective']['CPU_NAME']='generic'
    elif bad=='JIT':cfg['cache_context']['effective']['DISABLE_JIT']=True
    elif bad=='loop':cfg['cache_context']['effective']['LOOP_VECTORIZE']=0
    else:cfg['cache_context']['R_market_sha256']='a'*64
    with pytest.raises((ValueError,PermissionError)):C.validate_config(cfg)


def test_empty_selected_set_is_rejected(tmp_path):
    out=tmp_path.resolve();(out/'selected').mkdir();value=dict(input_proof={},selected_refs={})
    (out/'inputs.json').write_text(json.dumps(value));(out/'selected/manifest.json').write_text(json.dumps(value))
    with pytest.raises(ValueError):mod('evidence').verify_inputs(out)


@pytest.mark.parametrize('bad',['position_length','position_dtype','timestamp_order','position_sha','child_length','child_nonfinite'])
def test_saved_callback_semantic_arrays_are_not_only_file_references(own_archive,bad):
    E=mod('evidence');out=Path(own_archive['saved_stage']['out']);folder=out/'01'
    payload=json.loads((folder/'payload.json').read_text());cfg=json.loads((out/'config.json').read_text())
    inputs=json.loads((out/'inputs.json').read_text());descriptor=cfg['descriptors'][1]
    if bad=='position_sha':
        payload['position_sha256']='0'*64
        with pytest.raises(ValueError):E.verify_payload(folder,payload,cfg,descriptor,inputs)
        return
    target=payload['children'][0]['answer']['positions']['AFLT'] if bad in ('child_length','child_nonfinite') else payload['timestamps']['AFLT'] if bad=='timestamp_order' else payload['positions']['AFLT']
    path=folder/target['artifact'];old=path.read_bytes()
    array=np.load(path,allow_pickle=False)
    changed=array[::-1] if bad=='timestamp_order' else array.astype('float32') if bad=='position_dtype' else np.full_like(array,np.nan) if bad=='child_nonfinite' else array[:1]
    try:
        with path.open('wb') as stream:np.save(stream,changed,allow_pickle=False)
        with pytest.raises(ValueError):E.verify_payload(folder,payload,cfg,descriptor,inputs)
    finally:path.write_bytes(old)


@pytest.mark.parametrize('bad',['root_config','root_request','root_inventory','runtime','cache_extra','case_array','case_manifest','metrics','duplicate_START','extra_root','extra_selected'])
def test_saved_archive_corruption_fails_without_financial_recalculation(own_archive,monkeypatch,bad):
    E=mod('evidence');out=Path(own_archive['saved_stage']['out']);restore=None;created=None
    def forbidden(*args,**kwargs):raise AssertionError('FINANCIAL_OR_RAW_RECALC_IN_SAVED_CHECK')
    monkeypatch.setattr(E,'callback',forbidden);monkeypatch.setattr(mod('inputs'),'load_selected',forbidden)
    monkeypatch.setattr(mod('run'),'run_schedule',forbidden)
    if bad=='root_config':path=out/'config.json';new=path.read_bytes()+b' '
    elif bad=='root_request':path=out/'worker_request.json';new=path.read_bytes()+b' '
    elif bad=='root_inventory':
        path=out/'root_evidence.json';obj=json.loads(path.read_text());obj['artifacts'].pop('inputs.json');new=json.dumps(obj).encode()
    elif bad=='runtime':path=out/'runtime/scripts/diap/c_dannye.py';new=path.read_bytes()+b'\n# changed synthetic artifact\n'
    elif bad in ('cache_extra','extra_root','extra_selected'):
        path=out/('cache/numba/extra' if bad=='cache_extra' else 'selected/extra' if bad=='extra_selected' else 'extra');new=b'not allowed';created=path
    elif bad=='case_array':
        payload=json.loads((out/'01/payload.json').read_text());path=out/'01'/payload['positions']['AFLT']['artifact'];new=path.read_bytes()+b'changed'
    elif bad=='case_manifest':
        path=out/'01/manifest.json';obj=json.loads(path.read_text());obj['artifacts'].pop(next(iter(obj['artifacts'])));new=json.dumps(obj).encode()
    elif bad=='metrics':path=out/'01/metrics.json';new=path.read_bytes()+b' '
    else:
        path=out/'outcomes.jsonl';old=path.read_bytes();new=old+old.splitlines()[0]+b'\n'
    if created is None:restore=path.read_bytes()
    try:
        path.write_bytes(new)
        with pytest.raises(ValueError):E.verify(out)
    finally:
        if created is not None:created.unlink()
        else:path.write_bytes(restore)


def test_saved_verify_and_deferred_compare_do_not_recalculate(own_archive,monkeypatch):
    E=mod('evidence');out=Path(own_archive['saved_stage']['out']);author=own_archive['saved_stage']['author_absent']
    def forbidden(*args,**kwargs):raise AssertionError('SAVED_MODE_RECALCULATED')
    monkeypatch.setattr(E,'callback',forbidden);monkeypatch.setattr(mod('inputs'),'load_selected',forbidden)
    monkeypatch.setattr(importlib.import_module('s5_1734_r_only_independent'),'evaluate_synthetic_or_selected',forbidden)
    monkeypatch.setattr(importlib.import_module('s5_1734_r_only_metrics'),'metrics',forbidden)
    IO=importlib.import_module('s5_1734_r_io')
    for key in ('read_prices','read_index','read_dividends','read_rate'):monkeypatch.setattr(IO,key,forbidden)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    assert E.verify(out)['actual_calls']==22
    assert E.compare_saved(out,author)['status']=='DEFERRED'
    assert hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}


@pytest.mark.parametrize('case',['launch_existing','launch_denied','worker_bootstrap','worker_result.json',
    'worker_outcomes.jsonl','worker_inputs.json','worker_worker_claim.json','worker_worker_failure.json',
    'worker_launch_failure.json','worker_worker_finished.json','worker_launch_finished.json'])
def test_own_launcher_worker_phase_and_existing_output_are_fail_closed(tmp_path,monkeypatch,case):
    helper=importlib.import_module('s5_1734_r_independent_check_fixtures')
    helper.lifecycle_case(tmp_path,monkeypatch,case)


def test_previous_success_survives_later_error_and_same_case_cannot_rerun(tmp_path):
    E=mod('evidence');out=tmp_path/'out';out.mkdir();ledger=tmp_path/'own.csv'
    first=E.evaluate('base',lambda:dict(tiny=np.array([0.,1.])),lambda r:dict(net=1.),out,ledger,'own')
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'base').iterdir()};calls=[]
    def fail():raise ValueError('later independent failure')
    second=E.evaluate('01',fail,lambda r:r,out,ledger,'own')
    with pytest.raises(FileExistsError):E.evaluate('base',lambda:calls.append('forbidden'),lambda r:r,out,ledger,'own')
    assert first['event']=='SUCCESS' and second['event']=='ERROR' and not calls
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'base').iterdir()}


def test_pure_approval_validator_requires_real_SHA_format(monkeypatch):
    C=mod('contract');cfg=config(False);bad='not-a-sha';payload=approval(cfg,bad)
    monkeypatch.setattr(C,'source_hashes',lambda:cfg['source_sha256'])
    with pytest.raises((ValueError,PermissionError)):C.validate_approval(cfg,payload,bad)


@pytest.fixture(scope='module')
def native_saved_archive(own_archive):
    own=Path(own_archive['saved_stage']['out']);out=own.parent/('native_author_'+own.name);answer=out.with_name(out.name+'_proof.json')
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_r_independent_check_fixtures.py'),'--native-author',str(out),str(own),str(answer)],
        capture_output=True,text=True,timeout=300)
    assert result.returncode==0,result.stderr[-14000:]
    return json.loads(answer.read_text())


def test_saved_comparison_full22_against_actual_native_fixture(own_archive,native_saved_archive,monkeypatch):
    E=mod('evidence');helper=importlib.import_module('s5_1734_r_independent_check_fixtures')
    out=Path(own_archive['saved_stage']['out'])
    def forbidden(*a,**kw):raise AssertionError('FINANCIAL_RECALC_DURING_COMPARE')
    monkeypatch.setattr(E,'callback',forbidden);monkeypatch.setattr(mod('inputs'),'load_selected',forbidden)
    monkeypatch.setattr(importlib.import_module('s5_1734_r_only_independent'),'evaluate_synthetic_or_selected',forbidden)
    with helper.paired_compare(out,native_saved_archive):
        result=E.compare_saved(out,native_saved_archive['author'])
        assert result==dict(status='SAVED COMPARISON PASS',fixed_callbacks=22,historical_computation=False)


@pytest.mark.parametrize('bad',['path','result_sha','inputs_sha'])
def test_saved_author_attestation_is_not_replaceable(own_archive,native_saved_archive,monkeypatch,bad):
    E=mod('evidence');helper=importlib.import_module('s5_1734_r_independent_check_fixtures');out=Path(own_archive['saved_stage']['out'])
    info=dict(native_saved_archive)
    if bad=='result_sha':info['result_sha256']='0'*64
    elif bad=='inputs_sha':info['inputs_sha256']='0'*64
    monkeypatch.setattr(E,'verify',lambda *a:None) # independent saved integrity covered separately
    with helper.paired_compare(out,info):
        with pytest.raises(PermissionError):E.compare_saved(out,out/'foreign' if bad=='path' else info['author'])


def test_saved_equal_accepts_legitimate_open_series_NaT_but_not_fake_exit():
    E=mod('evidence');frame=pd.DataFrame(dict(ticker=['T'],vhod=[pd.Timestamp('2021-12-30 18:30')],vyhod=[pd.NaT],ves=[.037],rezultat=[.1]))
    E.equal(frame,frame.copy(),'open weighted series')
    changed=frame.copy();changed['vyhod']=pd.Timestamp('2021-12-30 18:40')
    with pytest.raises(ValueError):E.equal(frame,changed,'invented filled exit')


@pytest.mark.parametrize('kind',['child','timestamp','net','journal'])
def test_saved_comparison_checks_each_required_quantity(own_archive,native_saved_archive,monkeypatch,kind):
    helper=importlib.import_module('s5_1734_r_independent_check_fixtures')
    helper.mismatched_author_quantity(own_archive['saved_stage']['out'],native_saved_archive,monkeypatch,kind)
