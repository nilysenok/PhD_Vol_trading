"""Independent actual-replay entry gate. No arrays/readers imported here."""
from hashlib import sha256
from pathlib import Path
import json

REPO=Path(__file__).resolve().parents[4]
ROOT=REPO/'docs/plany/gibrid'


def digest(path):
    value=sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):value.update(chunk)
    return value.hexdigest()


def keys():
    return {f'{tag}_{block}_{h}' for tag,year in (('full',2016),('T2019',2018))
        for block in [f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        for h in (1,5,22)}


def authorize(args,caller):
    if not args.process_root_authorized:
        raise ValueError('INDEPENDENT_A1_PROCESS_READ_NOT_GRANTED')
    # Same root process grant; no second auth document or scope expansion.
    from models_v2.gl3v.gibrid.a1_input840 import preflight,frozen
    permit=preflight('process',caller)
    for name in ('process_guard.py','process_verify.py','process_compare.py','process_reference.py',
                 'kernel_reference.py','head_reference.py','bank_reference.py','native_clock.py'):
        frozen(Path(__file__).resolve().parent/name)
    frozen(REPO/'models_v2/gl3v/gibrid/own_lj_io.py')
    bound={ROOT/'prospective_840_A1/READ_AUTH.json':args.grant_sha256,
           ROOT/'prospective_840_A1/SOURCE_CODE_LOCK.json':args.lock_sha256,
           ROOT/'review_840_A1/numeric_validation.json':args.numeric_review_sha256}
    for path,expected in bound.items():
        if not expected or digest(path)!=expected:raise ValueError('INDEPENDENT_A1_BOUND_METADATA_CHANGED')
        frozen(path)
    path=ROOT/'early_840_A1_inputs/manifest.json'
    if not args.manifest_sha256 or digest(path)!=args.manifest_sha256:
        raise ValueError('INDEPENDENT_A1_MANIFEST_CHANGED')
    manifest=json.loads(path.read_text())
    if manifest['scope']!='A1_OWN_RAW_DEV_PROCESS_ONLY' or manifest['permit']!=permit:
        raise ValueError('INDEPENDENT_A1_MANIFEST_SCOPE')
    if any(manifest[k] for k in ('head_fit','current_Y_reads','quality','final')):
        raise ValueError('INDEPENDENT_A1_FORBIDDEN_STAGE')
    records=manifest['arrays'];expected=keys()
    if set(records)!=expected or {p.name for p in path.parent.glob('*.npz')}!={k+'.npz' for k in expected}:
        raise ValueError('INDEPENDENT_A1_EXACT54_BEFORE_ARRAY_READ')
    for key in sorted(expected):
        row=records[key]
        if row['file']!=key+'.npz' or digest(path.parent/row['file'])!=row['sha256']:
            raise ValueError('INDEPENDENT_A1_WHOLE54_CHANGED')
    native_path=ROOT/'civil_provider_dev/data/manifest.json'
    frozen(native_path)
    native=json.loads(native_path.read_text())
    native_rows={row['key']:row for row in native['records']}
    if len(native['records'])!=54 or set(native_rows)!=expected:
        raise ValueError('INDEPENDENT_A1_NATIVE_EXACT54')
    intent=json.loads((path.parent/'RUN_INTENT.json').read_text())
    if intent!=dict(scope='A1_OWN_RAW_DEV_PROCESS_ONLY',permit=permit,
        native_manifest_sha256=digest(native_path),endpoints=permit['endpoints'],
        purpose='PROCESS_AND_PRECONTROL_NO_HEAD_OR_QUALITY'):
        raise ValueError('INDEPENDENT_A1_RUN_INTENT_CHANGED')
    if manifest['native_manifest_sha256']!=digest(native_path):
        raise ValueError('INDEPENDENT_A1_NATIVE_BINDING')
    for key,row in native_rows.items():
        if row['file']!=key+'.npz' or digest(native_path.parent/row['file'])!=row['sha256']:
            raise ValueError('INDEPENDENT_A1_NATIVE_WHOLE54_CHANGED')
    if digest(Path(permit['source_path']))!=permit['source_file_sha256']:
        raise ValueError('INDEPENDENT_A1_RAW_SOURCE_CHANGED')
    return permit,manifest,native_rows


def payload_fields():
    common=set('tag block h names cut end s parameter_sha source_native_sha active teacher_counts potential rank tau reference query_support head_policy full_spectrum residual_H residual_S nuisance_C nuisance_H D'.split())
    common.update('query_'+k for k in ('LJ','mu','x','ready','state','last_date','quote_sha'))
    common.update('civil_'+k for k in ('s','mu','reason','state','last_date'))
    common.update('train_'+k for k in ('s','i','v','x','LJ','row','key','quote_sha'))
    common.update('process_'+k for k in ('cut','names','counts','active','ell','state_cold','ready','pi','civil_counts','pair_i','pair_next_date','pair_e','pair_age','pair_en','pair_reward','pair_weight','pair_D','filtered_counts','cold_reason'))
    common.update('process_kernel_'+k for k in ('p','r','count','total','pc','mc','pa','ma','prior_probability','prior_reward','pooled_prior_reward'))
    return common
