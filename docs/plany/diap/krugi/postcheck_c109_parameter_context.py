"""Stdlib-only original152 source/fact mirror, never original OUT mutation."""
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import stat


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def logical_paths(mapping):
    """Validate metadata destinations before any context directories or copies."""
    names=set()
    for name in mapping:
        if not isinstance(name,str) or not name or '\\' in name:
            raise ValueError('Unsafe logical source path')
        item=PurePosixPath(name)
        if item.is_absolute() or str(item)!=name or any(p in ('.','..') for p in item.parts):
            raise ValueError('Noncanonical logical source path')
        names.add(name)
    for name in names:
        if any(str(parent) in names for parent in PurePosixPath(name).parents):
            raise ValueError('Logical source file/directory collision')
    stems=[PurePosixPath(name).stem for name in names if name.endswith('.py')]
    if len(stems)!=len(set(stems)):
        raise ValueError('Ambiguous original module basename')


def safe(root,relative):
    item=PurePosixPath(relative)
    if item.is_absolute() or not item.parts or any(p in ('.','..') for p in item.parts):
        raise ValueError('Unsafe archived relative path')
    root=Path(root).absolute();path=root
    if root.is_symlink():raise ValueError('Symlink source root')
    for part in item.parts:
        path=path/part
        if path.is_symlink():raise ValueError('Symlink archived path')
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Missing/outside archived file')
    return path


def read_original(out,allow_actual=False):
    out=Path(out).absolute()
    root=out/'selected' if (out/'selected').is_dir() else out
    provenance=json.loads((root/'provenance.json').read_text())['provenance']
    if provenance.get('synthetic') is not True and not allow_actual:
        raise PermissionError('Actual saved artifacts require separate root saved-only GO')
    code=provenance['code_sha256'];facts=provenance['contract_sha256']
    if len(code)!=140 or len(facts)!=12 or set(code)&set(facts):
        raise ValueError('Original exact140/12 inventory required')
    if any(not p.endswith('.py') for p in code):raise ValueError('Non-Python source member')
    events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    archives=[r['artifacts'] for r in events if r['status']=='SOURCE_SNAPSHOTS']
    expected=dict(code,**facts)
    logical_paths(expected)
    if len(archives)!=1 or set(archives[0])!=set(expected)|{'synthetic_proof'}:
        raise ValueError('Original archive inventory missing/extra')
    files={}
    for name,digest in expected.items():
        record=archives[0][name];path=safe(root,record['path'])
        if record['sha256']!=digest or sha(path)!=digest:raise ValueError('Original archive hash differs')
        files[name]=str(path)
    proof=safe(root,archives[0]['synthetic_proof']['path'])
    if sha(proof)!=archives[0]['synthetic_proof']['sha256']:
        raise ValueError('Original authorization hash differs')
    authorization=json.loads(proof.read_text())
    declared=provenance.get('authorization')
    if declared is None and provenance.get('synthetic') is True:
        declared=provenance.get('generated_context_authorization')
    if authorization!=declared:
        raise ValueError('Original archived authorization differs')
    bound=authorization['synthetic']
    if bound.get('status')!='PASS' or any(bound.get(k)!=provenance[k] for k in ('code_sha256','contract_sha256','environment')):
        raise ValueError('Original authorization proof map/environment differs')
    return dict(out=str(out),root=str(root),provenance=provenance,files=files,
        original_map=expected,code_sha256=code,contract_sha256=facts,environment=bound['environment'],
        original_tree=inventory(out))


def inventory(root):
    root=Path(root);result={}
    if root.is_symlink():raise ValueError('Symlink context')
    for p in root.rglob('*'):
        if p.is_symlink():raise ValueError('Symlink context member')
        if p.is_file():result[str(p.relative_to(root))]=sha(p)
    return result


def prepare_context(own_out,author_out,mirror_dir,qualification,*,allow_actual=False):
    a,b=(read_original(p,allow_actual) for p in (own_out,author_out))
    if a['original_map']!=b['original_map'] or a['environment']!=b['environment']:
        raise ValueError('Mixed original roles/source/environment')
    if qualification['environment']!=a['environment']:
        raise ValueError('Qualified overlay environment differs')
    target=Path(mirror_dir).absolute()
    if target.exists() or target.is_symlink():raise FileExistsError('Context must be fresh')
    if any(target.resolve().is_relative_to(Path(r['out']).resolve()) for r in (a,b)):
        raise ValueError('Context cannot be written inside original OUT')
    if any(p.is_symlink() for p in target.parents):raise ValueError('Symlink context parent')
    original_paths=set(a['original_map']);overlay=qualification['overlay_sha256']
    if not overlay or any(not Path(p).name.startswith('postcheck_c109_parameter') or not p.endswith('.py') for p in overlay):
        raise ValueError('Unapproved overlay member/name')
    if len({Path(p).name for p in overlay})!=len(overlay):
        raise ValueError('Overlay basename collision')
    if set(Path(p).name for p in overlay)&set(Path(p).name for p in original_paths):
        raise ValueError('Overlay shadows original module')
    target.mkdir();mirror=target/'mirror';layer=target/'overlay'
    for name,digest in a['original_map'].items():
        destination=mirror/name;destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(Path(a['files'][name]).read_bytes())
        if sha(destination)!=digest:raise ValueError('Mirror copy hash differs')
    layer.mkdir()
    for source,digest in overlay.items():
        source=Path(source)
        if source.is_symlink() or sha(source)!=digest:raise ValueError('Overlay source changed')
        (layer/source.name).write_bytes(source.read_bytes())
    before=inventory(target)
    expected={'mirror/'+p:s for p,s in a['original_map'].items()}
    expected.update({'overlay/'+Path(p).name:s for p,s in overlay.items()})
    if before!=expected:raise ValueError('Missing/extra context source')
    record=dict(roles={'independent':a,'author':b},mirror=str(mirror),overlay=str(layer),
        inventory=before,environment=a['environment'],packages=qualification['packages'],
        runtime_cache=str(target.parent/'runtime_cache'))
    record['context_sha256']=hashlib.sha256(canonical(record).encode()).hexdigest()
    for p in target.rglob('*'):
        if p.is_file():p.chmod(stat.S_IRUSR|stat.S_IRGRP|stat.S_IROTH)
    return record


def verify_context(context):
    record=dict(context);expected=record.pop('context_sha256')
    if hashlib.sha256(canonical(record).encode()).hexdigest()!=expected:
        raise ValueError('Context certificate changed')
    if inventory(Path(context['mirror']).parent)!=context['inventory']:
        raise ValueError('Context changed or gained extra/mixed files')
    for role in context['roles'].values():
        if inventory(role['out'])!=role['original_tree']:
            raise ValueError('Original OUT bytes/inventory changed during postcheck')
        for name,path in role['files'].items():
            if sha(path)!=role['original_map'][name]:raise ValueError('Original archived source changed')
