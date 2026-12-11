"""Independent R_ONLY schema and external parent authority; stdlib only."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

import s5_1734_r_only as A
from s5_1734_r_artifacts import sha_file,sha_json

ROOT,BASE,IDS=A.ROOT,A.BASE,A.IDS
NEW_NAMES=tuple('s5_1734_r_independent_'+s+'.py' for s in ('contract','inputs','evidence','run'))
REF_NAMES=tuple('s5_1734_r_only_'+s+'.py' for s in ('independent','features','engine','money','metrics'))
LIMITATIONS=['frozen RAW IRAO direct and indirect unit-gap scope',
    'known 2014 key-rate effective-date limitation; no C105 patch']
PROOF_KEYS={'schema','stage','role','run_id','config_sha256','source_sha256',
    'descriptor_sha256','goal_sha256','goal_values','baseline_sha256','baseline_provenance',
    'cache_context_sha256','author_pass','parent_check','limitations'}
GOALS=dict(S5=dict(sharpe_ew=1.28,dohodnost_pct=1.8,ekspoziciya_pct=1.1,
    sdelok_vhodov_v_god=.74,prosadka_pct=-1.9,dolya_pribylnyh_dnej_pct=57.8),
    S6=dict(sharpe_ew=2.06,dohodnost_pct=3.7,ekspoziciya_pct=3.1,
    sdelok_vhodov_v_god=2.,prosadka_pct=-4.7,dolya_pribylnyh_dnej_pct=61.4))


def source_hashes():
    names=NEW_NAMES+REF_NAMES+A.SOURCE_NAMES
    return {str((BASE/n).relative_to(ROOT)):sha_file(BASE/n) for n in names}


def validate_frozen_sources():
    for name in REF_NAMES+A.SOURCE_NAMES:
        path=BASE/name;relative=path.relative_to(ROOT).as_posix()
        saved=subprocess.check_output(['git','show',f'bfa50e5f2:{relative}'],cwd=ROOT)
        if path.read_bytes()!=saved:
            raise PermissionError(f'Immutable reference/shared wrapper changed:{name}')


def parse_goals(data):
    rows=list(csv.DictReader(io.StringIO(data.decode('utf-8'))));values={k:{} for k in GOALS}
    for row in rows:
        strategy,key=row['strategiya'],row['pokazatel']
        if strategy not in values or key in values[strategy]:
            raise ValueError('Unknown/duplicate goal identity')
        values[strategy][key]=float(row['znachenie'])
    if values!=GOALS:
        raise ValueError('Exact goal values changed')
    return values


def validate_config(config):
    if set(config)!=A.KEYS:
        raise ValueError('Unknown/missing independent R_ONLY config fields')
    exact=dict(schema=1,stage='R_ONLY',role='independent',canonical_root=str(ROOT),
        canonical_branch='gl3-v-diap',revision=A.REV,engine_sha256=A.ENGINE_SHA,
        closure_sha256=A.ENGINE_CLOSURE_SHA,size=.74,K=20,permitted_rezhim='razrabotka',
        tf='M10',end='2021-12-30',windows=A.WINDOWS,tickers=A.TICKERS)
    if any(config[k]!=v for k,v in exact.items()) or not isinstance(config['run_id'],str) or not config['run_id']:
        raise PermissionError('Independent fixed R_ONLY contract changed')
    if config['descriptors']!=A.fixed_descriptors() or config['descriptor_sha256']!=sha_json(config['descriptors']):
        raise ValueError('Fixed22 descriptions/order/hash changed')
    if config['source_sha256']!=source_hashes():
        raise ValueError('Independent full16 source closure changed')
    validate_frozen_sources()
    goal=ROOT/'docs/plany/diap/celi_chestnyj.csv'
    if config['goal_sha256']!=sha_file(goal):
        raise ValueError('Goal SHA changed')
    parse_goals(goal.read_bytes());A.validate_packages(config['packages'])
    validate_cache_context(config['cache_context'])
    out=Path(config['out'])
    if not out.is_absolute() or out.resolve().parent!=ROOT/'data/run' or not out.name.startswith('diap_s5_1734_R_independent_'):
        raise ValueError('Own output must be new canonical independent directory')
    ledger=ROOT/'docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_independent_S5.csv'
    if Path(config['ledger'])!=ledger or set(config['routes'])!=set(A.relative_inputs()):
        raise ValueError('Independent route/ledger allowlist changed')
    A.validate_route_names(config)
    required={f'{w}_{k}' for w in A.WINDOWS for k in ('sharpe_ew','sharpe_ew_252',
        'dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct','ekspoziciya_pct',
        'sdelok_vhodov_v_god','n_dnej','vhodov')}|{'R_mera'}
    if set(config['baseline'])!=required:
        raise ValueError('R-only baseline28 changed')
    return config


def validate_cache_context(context):
    if not isinstance(context,dict) or set(context)!={'effective','synthetic_proof_sha256','synthetic_fixture_sha256'}:
        raise ValueError('Pinned compiler and explicitly synthetic provenance required')
    if any(not hexadecimal(context[k]) for k in ('synthetic_proof_sha256','synthetic_fixture_sha256')):
        raise ValueError('Synthetic calibration digests malformed')
    actual=context['effective']
    keys={'DISABLE_JIT','CPU_NAME','CPU_FEATURES','OPT','LOOP_VECTORIZE','SLP_VECTORIZE','host_cpu','host_features'}
    if not isinstance(actual,dict) or set(actual)!=keys:
        raise ValueError('Exact independent compiler option fields required')
    if actual['DISABLE_JIT'] is not False or actual['CPU_NAME'] is not None or actual['CPU_FEATURES'] is not None:
        raise ValueError('JIT/default CPU target cannot be changed')
    if any(type(actual[k]) is not int or actual[k]!=v for k,v in dict(OPT=3,LOOP_VECTORIZE=1,SLP_VECTORIZE=0).items()):
        raise ValueError('Native compiler/vectorization options changed')
    if not isinstance(actual['host_cpu'],str) or not actual['host_cpu'].strip() or not isinstance(actual['host_features'],str):
        raise ValueError('Pinned host CPU/features missing')
    return context


def hexadecimal(value,n=64):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{'+str(n)+'}',value) is not None


def validate_proof(config,proof):
    if set(proof)!=PROOF_KEYS:
        raise ValueError('Exact independent proof fields required')
    expected=dict(schema=1,stage='R_ONLY',role='independent',run_id=config['run_id'],
        config_sha256=sha_json(config),source_sha256=config['source_sha256'],
        descriptor_sha256=config['descriptor_sha256'],goal_sha256=config['goal_sha256'],
        goal_values=GOALS,baseline_sha256=sha_json(config['baseline']),
        cache_context_sha256=sha_json(config['cache_context']),limitations=LIMITATIONS)
    if any(proof[k]!=v for k,v in expected.items()):
        raise PermissionError('Proof/config/source/limitations crossbinding changed')
    provenance=proof['baseline_provenance']
    if set(provenance)!={'path','sha256','description_id','fields'}:
        raise ValueError('Baseline provenance schema changed')
    path=Path(provenance['path'])
    if (provenance['description_id']!='1734' or provenance['fields']!=sorted(config['baseline'])
        or not hexadecimal(provenance['sha256']) or not path.is_absolute()
        or not path.resolve().is_relative_to(ROOT/'docs/plany/diap')):
        raise ValueError('R-only baseline provenance identity changed')
    check_author_attestation(proof['author_pass']);check_parent_attestation(proof['parent_check'],config)
    if proof['author_pass']['run_id']==config['run_id']:
        raise PermissionError('Independent run_id must differ from author run_id')
    return proof


def check_author_attestation(value):
    keys={'stage','role','run_id','out','result_sha256','inputs_sha256','actual_calls','status','all_terminal'}
    if set(value)!=keys:
        raise ValueError('Author-pass attestation schema changed')
    fixed=dict(stage='R_ONLY',role='author',actual_calls=22,status='ARTIFACT PASS',all_terminal='SUCCESS')
    path=Path(value['out'])
    if (any(value[k]!=v for k,v in fixed.items()) or not value['run_id']
        or not path.is_absolute() or path.resolve().parent!=ROOT/'data/run'
        or not path.name.startswith('diap_s5_1734_R_author_')
        or any(not hexadecimal(value[k]) for k in ('result_sha256','inputs_sha256'))):
        raise PermissionError('Parent author22 PASS attestation changed')


def check_parent_attestation(value,config):
    keys={'codeleaf_commit','tests_sha256','synthetic_log_sha256','verdict_sha256','status','source_sha256'}
    if set(value)!=keys or value['status']!='PASS' or value['source_sha256']!=config['source_sha256']:
        raise ValueError('Parent synthetic attestation changed')
    if not hexadecimal(value['codeleaf_commit'],40) or any(not hexadecimal(value[k])
        for k in ('tests_sha256','synthetic_log_sha256','verdict_sha256')):
        raise ValueError('Parent proof digests/commit malformed')


def committed_json(path,expected_sha,commit):
    path=Path(path).resolve();relative=path.relative_to(ROOT).as_posix()
    if not relative.startswith('docs/plany/diap/') or not hexadecimal(expected_sha) or not hexadecimal(commit,40):
        raise PermissionError('Explicit canonical metadata/SHA/commit required')
    content=path.read_bytes()
    if hashlib.sha256(content).hexdigest()!=expected_sha:
        raise PermissionError('External parent metadata SHA mismatch')
    saved=subprocess.check_output(['git','show',f'{commit}:{relative}'],cwd=ROOT)
    if content!=saved:
        raise PermissionError('Parent metadata differs from committed bytes')
    subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],cwd=ROOT,check=True)
    return json.loads(content),dict(path=str(path),sha256=expected_sha,commit=commit)


def authorize(config,approval,expected_sha,approval_commit,proof,proof_sha,proof_commit):
    validate_config(config)
    evidence,proof_ref=committed_json(proof,proof_sha,proof_commit)
    validate_proof(config,evidence)
    payload,approval_ref=committed_json(approval,expected_sha,approval_commit)
    validate_approval(config,payload,proof_sha)
    top=subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=ROOT,text=True).strip()
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if Path(top).resolve()!=ROOT or branch!='gl3-v-diap':
        raise PermissionError('Canonical worktree/branch identity changed')
    return dict(approval=approval_ref,proof=proof_ref,scope='R_ONLY',role='independent',
        author_pass=evidence['author_pass'],limitations=LIMITATIONS)


def validate_approval(config,payload,proof_sha):
    if not hexadecimal(proof_sha):
        raise PermissionError('External proof SHA must be exact64hex')
    expected=dict(schema=1,issuer='parent',stage='R_ONLY',role='independent',
        run_id=config['run_id'],config_sha256=sha_json(config),allowed_ids=list(IDS),
        source_sha256=source_hashes(),proof_sha256=proof_sha)
    if payload!=expected:
        raise PermissionError('Independent approval role/proof/config/source changed')
    return payload
