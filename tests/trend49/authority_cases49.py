"""Inert source metadata only; does not import any producer financial code."""
import json
from pathlib import Path
import pytest
from .adapter49 import NEW,OVERLAYS,OWNED,check_rows,sha


def metadata(tmp):
    root=tmp/'root';old=root/'scripts/trend';old.mkdir(parents=True)
    source=tmp/'source';source.mkdir();rows=[]
    for name in sorted(OWNED):
        if name in OVERLAYS:(old/name).write_text('# old inert sentinel\n')
        (source/name).write_text('# current inert sentinel '+name+'\n')
        rows.append(dict(path=str(old/name),source=str(source/name),before=None if name in NEW else sha(old/name),after=sha(source/name)))
    return root,source,dict(rows=rows)


def test_strict11_complete_inert_metadata(tmp_path):
    root,source,data=metadata(tmp_path);assert set(check_rows(data,source,root))==OWNED

@pytest.mark.parametrize('which',['omitted','duplicate','hash','before','source','foreign'])
def test_strict11_never_waives_identity_or_pins(tmp_path,which):
    root,source,data=metadata(tmp_path)
    if which=='omitted':data['rows'].pop()
    elif which=='duplicate':data['rows'][-1]=data['rows'][0].copy()
    elif which=='hash':data['rows'][0]['after']='0'*64
    elif which=='before':
        row=next(r for r in data['rows'] if Path(r['path']).name in OVERLAYS);row['before']='0'*64
    elif which=='source':data['rows'][0]['source']=str(root/'foreign.py')
    else:data['rows'][0]['path']=str(root/'other'/Path(data['rows'][0]['path']).name)
    with pytest.raises(ValueError):check_rows(data,source,root)


@pytest.mark.parametrize('which',['valid','current','protected','before','FILES','scope_missing','symlink'])
def test_portable_installed_authority_fresh_exact_and_cold(api,tmp_path,which):
    import shutil
    from .adapter49 import ROOT,PROOF_REL,source_authority
    fake=tmp_path/'cold';(fake/'scripts/trend').mkdir(parents=True)
    # Authenticated code/proof metadata only: no market dataset or model results copied.
    scope=source_authority()
    for rel in set(scope['current_files'])|set(scope['protected383']):
        shutil.copyfile(ROOT/rel,fake/rel)
    shutil.copytree(ROOT/PROOF_REL,fake/PROOF_REL)
    if which=='current':(fake/next(iter(scope['current_files']))).write_text('# corrupt current\n')
    elif which=='protected':(fake/next(iter(scope['protected383']))).write_text('# corrupt protected\n')
    elif which=='before':(fake/next(iter(scope['before5'].values()))['snapshot']).write_text('# corrupt before\n')
    elif which=='FILES':(fake/PROOF_REL/'FILES_EXECUTED.json').write_text('{}\n')
    elif which=='scope_missing':(fake/PROOF_REL/'ROOT_SCOPE.json').unlink()
    elif which=='symlink':
        rel=next(iter(scope['current_files']));target=tmp_path/'outside.py';shutil.copyfile(fake/rel,target)
        (fake/rel).unlink();(fake/rel).symlink_to(target)
    if which=='valid':
        assert source_authority(fake)==scope
        import pandas as pd
        with pytest.raises(PermissionError):pd.read_parquet(ROOT/'DENIED_REAL_PAYLOAD.parquet')
        with pytest.raises(PermissionError):pd.DataFrame({'x':[1]}).to_parquet(ROOT/'DENIED_ROOT_WRITE.parquet')
        assert not (ROOT/'DENIED_ROOT_WRITE.parquet').exists()
    else:
        with pytest.raises((ValueError,FileNotFoundError)):source_authority(fake)
