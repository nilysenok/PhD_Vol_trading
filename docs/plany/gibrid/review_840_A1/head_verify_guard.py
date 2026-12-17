"""Independent HEAD replay gate; same root HEAD authorization, default closed."""
from pathlib import Path
import json
from .process_guard import ROOT,digest,keys

INPUT=ROOT/'early_840_A1_inputs'
OUTPUT=ROOT/'early_840_A1'


def authorize(args,caller):
    if not args.head_root_authorized:raise ValueError('INDEPENDENT_A1_HEAD_NOT_GRANTED')
    from models_v2.gl3v.gibrid.a1_head_guard840 import preflight
    from models_v2.gl3v.gibrid.a1_input840 import frozen
    permit,records,native=preflight(caller)
    for name in ('head_verify_guard.py','head_verify.py','head_verify_math.py','head_verify_io.py',
                 'head_reference.py','process_compare.py','process_guard.py'):
        frozen(Path(__file__).resolve().parent/name)
    pinned={ROOT/'prospective_840_A1/HEAD_READ_AUTH.json':args.grant_sha256,
            ROOT/'prospective_840_A1/HEAD_CALLER_CODE_LOCK.json':args.lock_sha256,
            ROOT/'review_840_A1/process_validation.json':args.process_proof_sha256}
    for path,sha in pinned.items():
        if not sha or digest(path)!=sha:raise ValueError('INDEPENDENT_A1_HEAD_PIN_CHANGED')
        frozen(path)
    path=OUTPUT/'manifest.json'
    if not args.manifest_sha256 or digest(path)!=args.manifest_sha256:
        raise ValueError('INDEPENDENT_A1_HEAD_MANIFEST_CHANGED')
    manifest=json.loads(path.read_text())
    if manifest['scope']!='A1_HEAD_NO_QUALITY' or manifest['permit']!=permit:
        raise ValueError('INDEPENDENT_A1_HEAD_SCOPE')
    if any(manifest[k] for k in ('current_Y_reads','quality','final')):
        raise ValueError('INDEPENDENT_A1_HEAD_FORBIDDEN_STAGE')
    if json.loads((OUTPUT/'RUN_INTENT.json').read_text())!=dict(scope='A1_HEAD_NO_QUALITY',permit=permit):
        raise ValueError('INDEPENDENT_A1_HEAD_INTENT_CHANGED')
    rows=manifest['arrays']
    if set(rows)!=keys() or {p.name for p in OUTPUT.glob('*.npz')}!={k+'.npz' for k in keys()}:
        raise ValueError('INDEPENDENT_A1_HEAD_EXACT54')
    for key,row in rows.items():
        if row['file']!=key+'.npz' or digest(OUTPUT/row['file'])!=row['sha256']:
            raise ValueError('INDEPENDENT_A1_HEAD_WHOLE54_CHANGED')
    for branch in native['branches']:
        if branch['branch'] not in ('full','T2019'):raise ValueError('INDEPENDENT_A1_HEAD_BRANCH')
        path=ROOT/'civil_provider_dev/data'/(branch['branch']+'_civil_issues.jsonl')
        if digest(path)!=branch['append_log_sha256']:raise ValueError('INDEPENDENT_A1_CIVIL_LEDGER_CHANGED')
    if digest(Path(permit['source_path']))!=permit['source_file_sha256']:
        raise ValueError('INDEPENDENT_A1_HEAD_RAW_CHANGED')
    return permit,records,native,manifest


def payload_fields():
    common=set('tag block h cut end names s query_LJ query_x query_ready civil_s active rank head_policy query_quote_sha forecasts eta civil_forecasts civil_eta civil_LJ civil_x certificate_columns parameter_source fit_take fit_r fit_Y fit_LJ support_counts actual_support input_file_sha256 issued_anchor_ledger_sha256 rules'.split())
    for rule in ('C','H','S'):
        common.add('fitted_'+rule)
        common.update(rule+'_'+key for key in ('beta_decimal','beta_decimal_precision','certificate','design','weights','pen','private','shared'))
    return common
