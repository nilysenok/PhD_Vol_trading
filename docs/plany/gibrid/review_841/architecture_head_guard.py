"""Same HEAD841 authority; independent actual reader defaults closed."""
import json
from pathlib import Path
from hashlib import sha256
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OUT=ROOT/'early_841_heads'


def digest(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):value.update(chunk)
    return value.hexdigest()


def authorize(args):
    if not args.head_root_authorized:raise ValueError('INDEPENDENT841_HEAD_NOT_GRANTED')
    from models_v2.gl3v.gibrid.options_head_guard841 import preflight,DOC,INPUT
    from models_v2.gl3v.gibrid.a1_input840 import frozen
    from models_v2.gl3v.gibrid.a1_native840 import expected_keys
    permit,records,lineage=preflight()
    preparation=json.loads((HERE/'architecture_HEAD_PREPARATION.json').read_text())
    frozen(HERE/'architecture_HEAD_PREPARATION.json')
    for relative,expected in preparation['source_sha256'].items():
        path=ROOT/relative;frozen(path);assert digest(path)==expected
    for path,sha in ((DOC/'HEAD_READ_AUTH.json',args.auth_sha256),(DOC/'HEAD_CALLER_CODE_LOCK.json',args.lock_sha256),
                     (HERE/'INPUT_ACTUAL_VALIDATION.json',args.input_proof_sha256)):
        assert sha and digest(path)==sha
    path=OUT/'manifest.json';assert args.manifest_sha256 and digest(path)==args.manifest_sha256
    manifest=json.loads(path.read_text());assert manifest['scope']=='OPTIONS841_HEAD_NO_QUALITY' and manifest['permit']==permit
    assert all(manifest[k]==0 for k in ('current_Y_reads','quality','final'))
    assert json.loads((OUT/'RUN_INTENT.json').read_text())==dict(scope='OPTIONS841_HEAD_NO_QUALITY',permit=permit)
    assert set(manifest['arrays'])==expected_keys() and {p.name for p in OUT.glob('*.npz')}=={k+'.npz' for k in records}
    for key,row in manifest['arrays'].items():assert row['file']==key+'.npz' and digest(OUT/row['file'])==row['sha256']
    for source in lineage['records'].values():
        for row in source.values():assert digest(ROOT/row['path'])==row['sha256']
    return permit,records,lineage,manifest,INPUT


def fields():
    from .architecture_input_guard import fields as input_fields
    value=input_fields()|set('head_policy fit_take fit_Y fit_LJ support_counts actual_support rules input_file_sha256 forecasts eta query_ready civil_forecasts civil_eta civil_ready projection_absolute projection_relative fitted_A fitted_L fitted_S'.split())
    parameters='beta_decimal beta_decimal_precision private shared certificate_json original_design original_penalty_hessian original_penalty_decimal weights weight_num weight_den original_rho_decimal original_weights_decimal preconditioner preconditioner_cholesky preconditioner_residual_abs preconditioner_residual_rel'.split()
    value.update(rule+'_'+name for rule in ('A','L','S') for name in parameters)
    return value
