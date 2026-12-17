"""Independent841 inputs: SAME registered purpose, default CLI closed."""
from pathlib import Path
from hashlib import sha256
import json
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3];ROOT=HERE.parent
OUT=ROOT/'early_841_inputs'


def digest(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):value.update(chunk)
    return value.hexdigest()


def authorize(args):
    if not args.input_root_authorized:raise ValueError('INDEPENDENT841_INPUT_NOT_GRANTED')
    from models_v2.gl3v.gibrid.options_guard841 import preflight,DOC
    from models_v2.gl3v.gibrid.a1_input840 import frozen
    from models_v2.gl3v.gibrid.a1_native840 import expected_keys
    permit=preflight()  # Same grant; our standalone code is frozen separately.
    for name in ('architecture_input_guard.py','architecture_input_verify.py','architecture_source.py',
                 'architecture_input_native.py','architecture_native.py','architecture_lineage.py',
                 'reserve_input_reference.py','reserve_input_reference_geometry.py','reserve_basis.py','reserve_geometry.py'):
        frozen(HERE/name)
    frozen(ROOT/'review_840_A1/head_verify_io.py')
    for path,sha in ((DOC/'INPUT_READ_AUTH.json',args.auth_sha256),(DOC/'SOURCE_CODE_LOCK.json',args.lock_sha256),
                     (DOC/'NATIVE_LINEAGE_IDENTITY.json',args.lineage_sha256)):
        assert sha and digest(path)==sha
    path=OUT/'manifest.json';assert args.manifest_sha256 and digest(path)==args.manifest_sha256
    manifest=json.loads(path.read_text());assert manifest['scope']=='OPTIONS841_DEV_INPUT_ONLY' and manifest['permit']==permit
    assert not any(manifest[k] for k in ('head_fit','current_Y_reads','quality','final'))
    intent=json.loads((OUT/'RUN_INTENT.json').read_text())
    assert intent==dict(scope=permit['scope'],permit=permit,purpose='SOURCE_GEOMETRY_NO_HEAD_OR_QUALITY')
    records=manifest['arrays'];assert set(records)==expected_keys() and {p.name for p in OUT.glob('*.npz')}=={k+'.npz' for k in records}
    for key,row in records.items():assert row['file']==key+'.npz' and digest(OUT/row['file'])==row['sha256']
    lineage=json.loads(Path(permit['lineage_manifest_path']).read_text())
    for record in lineage['records'].values():
        for source in record.values():assert digest(ROOT/source['path'])==source['sha256']
    for row in lineage['ledgers'].values():assert digest(ROOT/row['path'])==row['sha256']
    assert digest(permit['source_path'])==permit['source_file_sha256']
    return permit,manifest,lineage


def fields():
    value=set('tag block h names cut end s civil_s query_civil_index train_key train_row query_z civil_z query_LJ civil_LJ query_legacy_valid civil_legacy_valid query_pathvalid civil_pathvalid query_C query_level query_u civil_C civil_level civil_u source_native_sha source_parent_sha source_private_active_sha source_api_grant_sha source_lineage_sha source_ledger_sha train_s train_v train_i train_z train_LJ train_pathvalid counts updates shapes active selected take policy rank potential XA source_u Xq full_spectrum reference tau nuisance_A residual_level nuisance_L residual_shape preconditioner_cholesky parameter_sha query_common_ready query_joint_ready query_potential_counts civil_common_ready civil_joint_ready civil_potential_counts'.split())
    value.update('geometry_'+k for k in 'origins origin_weight_num origin_weight_den take weights weight_num weight_den D means c_mean knots knots_valid basis_mean G JB M'.split())
    for prefix in ('train','civil','query'):
        value.update(prefix+'_source_'+k for k in 'known coordinates c ratio date status coverage selected_dates reasons raw_sha snapshot_versions'.split())
    return value
