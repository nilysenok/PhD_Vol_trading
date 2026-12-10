"""Pure frozen1734 metadata/code checks. No R/V data, gate or signatures."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types

import pytest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'docs/plany/diap/krugi'
sys.path.insert(0,str(BASE))
import s5_1734_frozen_prepare as P
import s5_1734_frozen_contract as C
import s5_1734_frozen_worker as W

ACCEPTED=ROOT/'data/run/diap_s5_1734_frozen_prepare_03'


def read(out,name):
    return json.loads((out/f'{name}.json').read_text())


def write(out,name,value):
    (out/f'{name}.json').write_text(json.dumps(value,ensure_ascii=False,sort_keys=True))


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    out=tmp_path/'copied';shutil.copytree(ACCEPTED,out)
    monkeypatch.setattr(P,'OUT',out)
    return out


def test_exact31_sha_and_full_fixedpoint_closure():
    engine,core,full,cache=P.inventory()
    parts=[name+':'+hashlib.sha256(cache[name]).hexdigest() for name in sorted(engine)]
    assert len(engine)==31 and hashlib.sha256('\n'.join(parts).encode()).hexdigest()==C.ENGINE_SHA
    assert len(core)==32 and len(full)==35
    paths=P.git('ls-tree','-r','--name-only',C.REV,'scripts/diap').decode().splitlines()
    available={Path(x).stem for x in paths if x.endswith('.py') and len(Path(x).parts)==3}
    assert P.closure(full,available,dict(cache))==full
    assert full-core=={'luchshij_c_ustoj','luchshij_c_portfel','luchshij_c_tekst'}


def test_saved03_native_metadata_and_real_import_paths():
    snapshot,generated=read(ACCEPTED,'snapshot'),read(ACCEPTED,'descriptors')
    folder=(ACCEPTED/'runtime/scripts/diap').resolve()
    P.validate_descriptors(generated)
    assert generated['engine_sha256']==C.ENGINE_SHA
    assert generated['natural_roots']=={'D_ROOT':str(folder.parents[1]),'RE_ROOT':str(folder.parents[1])}
    assert len(generated['imported_sources'])==13
    for name,item in generated['imported_sources'].items():
        path=Path(item['path'])
        assert path.parent==folder and not path.is_symlink()
        assert C.sha(path)==item['sha256']==snapshot['files'][path.name]['sha256']
    assert not generated['native_guard_invoked'] and generated['market_calls']==0


def test_saved03_verification_without_strategy(prepared):
    P.verify_snapshot()


@pytest.mark.parametrize('which',['base','neighbour'])
@pytest.mark.parametrize('mutation',['size','K','formula','hash'])
def test_descriptor_mutations_rejected(which,mutation):
    generated=read(ACCEPTED,'descriptors')
    target=generated['base'] if which=='base' else generated['neighbours'][0]['opisanie']
    if mutation=='size':target['razmer']=.73
    elif mutation=='K':target['portfel'].pop()
    elif mutation=='formula':target['vremya_vyhoda']='10:20'
    elif which=='base':generated['base']['v']=999
    else:generated['neighbours'][0]['hash']='bad'
    with pytest.raises(ValueError):P.validate_descriptors(generated)


def test_neighbour_order_and_count_immutable():
    for mutation in ('order','missing'):
        generated=read(ACCEPTED,'descriptors')
        if mutation=='order':generated['neighbours'].reverse()
        else:generated['neighbours'].pop()
        with pytest.raises(ValueError):P.validate_descriptors(generated)


@pytest.mark.parametrize('mutation',['extra_source','changed_blob','missing_transitive','nonempty_cache','symlink_cache','file_cache'])
def test_inventory_mutations_fail_closed(prepared,mutation):
    folder=prepared/'runtime/scripts/diap';cache=folder/'__pycache__'
    if cache.exists():shutil.rmtree(cache)
    if mutation=='extra_source':(folder/'c_unapproved.py').write_text('raise RuntimeError("never import")')
    elif mutation=='changed_blob':(folder/'c_dannye.py').write_text('# mutated')
    elif mutation=='missing_transitive':(folder/'luchshij_c_tekst.py').unlink()
    elif mutation=='nonempty_cache':cache.mkdir();(cache/'unapproved.pyc').write_bytes(b'bad')
    elif mutation=='symlink_cache':
        target=prepared/'empty_cache';target.mkdir();cache.symlink_to(target,target_is_directory=True)
    else:cache.write_bytes(b'')
    with pytest.raises((ValueError,FileNotFoundError)):P.verify_snapshot()


def test_only_empty_real_cache_is_permitted(prepared):
    cache=prepared/'runtime/scripts/diap/__pycache__'
    if not cache.exists():cache.mkdir()
    assert cache.is_dir() and not cache.is_symlink() and not any(cache.iterdir())
    P.verify_snapshot()


def test_fake_signature_and_approved_fields_never_grant_execution():
    manifest=read(ACCEPTED,'manifest')
    with pytest.raises(PermissionError):C.validate_authorization(manifest)
    for field in ('routing_approval','r_proof_sha256','independent_verdict_sha256',
        'parent_signature','canonical_permission_commit','canonical_21_lock_commit'):
        manifest[field]='forged'
    manifest['routing']['status']='APPROVED'
    with pytest.raises(PermissionError,match='no executor/signature verifier'):
        C.validate_authorization(manifest)


def test_foreign_imported_module_path_is_rejected(tmp_path,monkeypatch):
    fake=types.ModuleType('c_unapproved_foreign');fake.__file__=str(tmp_path/'foreign.py')
    monkeypatch.setitem(sys.modules,'c_unapproved_foreign',fake)
    folder=(ACCEPTED/'runtime/scripts/diap').resolve()
    with pytest.raises(ValueError):W.imported_sources(folder,read(ACCEPTED,'snapshot')['files'])


def test_manifest_fixed_constants_fail_closed(prepared):
    manifest=read(prepared,'manifest')
    manifest['engine_sha256']='bad-sha'
    manifest['neighbour_hashes']=manifest['neighbour_hashes'][:-1]
    manifest['size']=.5
    write(prepared,'manifest',manifest)
    with pytest.raises(ValueError):P.verify_snapshot()


def test_worker_rejects_modified_blob_before_module_body_executes(prepared):
    folder=prepared/'runtime/scripts/diap'
    path=folder/'c_dannye.py'
    path.write_text('raise AssertionError("UNTRUSTED_BODY_EXECUTED")\n')
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_frozen_worker.py'),
        str(folder),str(prepared/'selected_base.json'),str(prepared/'snapshot.json'),
        str(prepared/'package_imports.json')],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'UNTRUSTED_BODY_EXECUTED' not in result.stderr


def test_worker_rejects_forged_snapshot_self_consistency_before_import(prepared):
    folder=prepared/'runtime/scripts/diap';path=folder/'c_dannye.py'
    path.write_text('raise AssertionError("FORGED_SNAPSHOT_BODY_EXECUTED")\n')
    snapshot=read(prepared,'snapshot')
    snapshot['files']['c_dannye.py']['sha256']=C.sha(path)
    snapshot['full_closure_sha256']=C.digest(snapshot['files'])
    write(prepared,'snapshot',snapshot)
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_frozen_worker.py'),
        str(folder),str(prepared/'selected_base.json'),str(prepared/'snapshot.json'),
        str(prepared/'package_imports.json')],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'FORGED_SNAPSHOT_BODY_EXECUTED' not in result.stderr


def test_valid_worker_regenerates21_in_fresh_process(prepared):
    folder=prepared/'runtime/scripts/diap'
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_frozen_worker.py'),
        str(folder),str(prepared/'selected_base.json'),str(prepared/'snapshot.json'),
        str(prepared/'package_imports.json')],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    generated=json.loads(result.stdout)
    P.validate_descriptors(generated)
    assert generated['engine_sha256']==C.ENGINE_SHA
    for item in generated['imported_sources'].values():
        assert Path(item['path']).parent==folder.resolve()


def test_forged_external_allowlist_cannot_execute_numerical_package(prepared):
    folder=prepared/'runtime/scripts/diap'
    evil=prepared/'unapproved/site-packages';package=evil/'numpy';package.mkdir(parents=True)
    (package/'__init__.py').write_text('raise AssertionError("UNAPPROVED_NUMPY_BODY")\n')
    bootstrap=read(prepared,'package_imports')
    bootstrap['allowed_site_packages']=[str(evil)]
    bootstrap['packages']={}
    write(prepared,'package_imports',bootstrap)
    result=subprocess.run([sys.executable,'-I','-B',str(BASE/'s5_1734_frozen_worker.py'),
        str(folder),str(prepared/'selected_base.json'),str(prepared/'snapshot.json'),
        str(prepared/'package_imports.json')],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'UNAPPROVED_NUMPY_BODY' not in result.stderr


def test_routing_proposal_is_unapproved_and_exact_allowlist():
    manifest=read(ACCEPTED,'manifest');routing=manifest['routing']
    assert routing['status']=='UNAPPROVED'
    assert routing['callback_allowlist']==[str(ROOT/'docs/plany/diap/cel/vorota_zamok.csv')]
    assert manifest['market_calls']==0 and not manifest['permission_issued']
    assert manifest['future_r_trace']['status']=='NOT_RUN'
