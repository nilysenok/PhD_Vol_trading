"""Pure frozen S5/1734 preparation. No market/guard/permission/gateway command.

Only git blobs, selected R-description metadata and native pure normalizer
are used. No .git, data link, permission, lock or canonical CEL write.
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
from importlib.machinery import PathFinder
from importlib.metadata import distributions
from importlib.metadata import version
import json
from pathlib import Path
import site
import subprocess
import sys

from s5_1734_frozen_contract import (REV,ENGINE_SHA,ENGINE_CLOSURE_SHA,BASE_HASH,
    EXPECTED,PREP03_MANIFEST_SHA,PREP03_WRAPPERS,digest,sha,routing_plan,
    future_r_trace,validate_authorization)

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent
OUT = ROOT/'data/run/diap_s5_1734_frozen_prepare_03'
AUX = {'luchshij_c_ustoj','luchshij_c_portfel'}


def git(*arguments):
    return subprocess.check_output(['git',*arguments],cwd=ROOT)


def blob(name):
    return git('show',f'{REV}:scripts/diap/{name}.py')


def module_names(source):
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.Import):
            names |= {item.name.split('.')[0] for item in node.names}
        elif isinstance(node,ast.ImportFrom) and node.module:
            names.add(node.module.split('.')[0])
        elif isinstance(node,ast.Call) and node.args:
            function = getattr(node.func,'id',getattr(node.func,'attr',''))
            argument = node.args[0]
            if function in ('_mod','import_module') and isinstance(argument,ast.Constant):
                if isinstance(argument.value,str):
                    names.add(argument.value)
    return names


def closure(seeds,available,cache):
    pending,result = set(seeds),set()
    while pending:
        name = pending.pop()
        if name in result:
            continue
        result.add(name)
        if name not in cache:
            cache[name] = blob(name)
        pending |= (module_names(cache[name])&available)-result
    return result


def inventory():
    paths = git('ls-tree','-r','--name-only',REV,'scripts/diap').decode().splitlines()
    available = {Path(p).stem for p in paths if p.endswith('.py') and len(Path(p).parts)==3}
    source = ast.parse(blob('c_dannye'))
    required = next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='FAJLY_SCHETA' for t in n.targets))
    engine = set(required)|{n for n in available if n.startswith('c_')}
    cache = {name:blob(name) for name in engine}
    parts = [n+':'+hashlib.sha256(cache[n]).hexdigest() for n in sorted(engine)]
    actual = hashlib.sha256('\n'.join(parts).encode()).hexdigest()
    if len(engine)!=31 or actual!=ENGINE_SHA:
        raise ValueError('Frozen31 engine inventory/SHA differs from approved source')
    engine_closure = closure(engine,available,cache)
    lines = [f'scripts/diap/{n}.py:'+hashlib.sha256(cache[n]).hexdigest() for n in sorted(engine_closure)]
    if len(engine_closure)!=32 or hashlib.sha256('\n'.join(lines).encode()).hexdigest()!=ENGINE_CLOSURE_SHA:
        raise ValueError('Frozen32 engine import closure differs from review')
    full = closure(engine_closure|AUX,available,cache)
    return engine,engine_closure,full,cache


def selected_base():
    """Only approved R-description fields of1734; no R/V numbers or opening rows."""
    path = ROOT/'docs/plany/diap/cel/reestr.csv'
    with path.open(newline='') as stream:
        row = next(r for r in csv.DictReader(stream) if r['nomer']=='1734')
    value = {key:row[key] for key in ('nomer','hash','sha_koda','kartochka','nomer_v_kartochke')}
    value['opisanie'] = json.loads(row['opisanie'])
    if value['hash']!=BASE_HASH or value['sha_koda']!=ENGINE_SHA:
        raise ValueError('Approved R-description metadata differs from frozen base')
    return value


def write_json(path,value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)+'\n')


def package_imports():
    """Explicit external package directory; do not execute user .pth files."""
    folder = Path(site.getusersitepackages()).resolve()
    if folder.name!='site-packages' or folder==ROOT or ROOT in folder.parents:
        raise ValueError('Package allowlist must be an external site-packages directory')
    packages = {}
    for name in ('numpy','pandas','pyarrow','numba'):
        spec = importlib.util.find_spec(name)
        origin = Path(spec.origin).resolve()
        if folder not in origin.parents:
            raise ValueError(f'Unexpected numerical-package source: {name}')
        packages[name] = dict(origin=str(origin),version=version(name))
    return dict(allowed_site_packages=[str(folder)],packages=packages,
        process_flags=['-I','-B'],pth_execution=False,local_engine_path_priority=0)


def validate_packages(config):
    """Trust the approved external root, not a self-reported package manifest."""
    external = Path(site.getusersitepackages()).resolve()
    names = {'numpy','pandas','pyarrow','numba'}
    if config.get('allowed_site_packages')!=[str(external)] or set(config.get('packages',{}))!=names:
        raise ValueError('Unapproved package root or incomplete four-package binding')
    if config.get('process_flags')!=['-I','-B'] or config.get('pth_execution') is not False:
        raise ValueError('Unexpected bootstrap flags/pth execution')
    if config.get('local_engine_path_priority')!=0:
        raise ValueError('Frozen modules must have first import priority')
    versions = {}
    for distribution in distributions(path=[str(external)]):
        name = (distribution.metadata.get('Name') or '').lower().replace('_','-')
        if name in names:
            if name in versions:
                raise ValueError(f'Ambiguous installed package metadata: {name}')
            versions[name] = distribution.version
    for name in sorted(names):
        spec = PathFinder.find_spec(name,[str(external)])
        if spec is None or spec.origin is None:
            raise ValueError(f'Approved package is missing: {name}')
        origin = Path(spec.origin).resolve()
        expected = dict(origin=str(origin),version=versions.get(name))
        if external not in origin.parents or expected['version'] is None:
            raise ValueError(f'Untrusted package path/version: {name}')
        if config['packages'][name]!=expected:
            raise ValueError(f'Changed package origin/version: {name}')
    return external


def validate_runtime(folder,snapshot):
    """Verify original git objects and physical files BEFORE any engine import."""
    folder = Path(folder)
    if folder.is_symlink() or any(p.is_symlink() for p in folder.parents):
        raise ValueError('Linked runtime path is not approved')
    engine,core,full,cache = inventory()
    fields = dict(revision=REV,engine_sha256=ENGINE_SHA,engine_closure_sha256=ENGINE_CLOSURE_SHA,
        engine_count=31,engine_closure_count=32,full_closure_count=len(full),
        auxiliary_names=sorted(full-core))
    if any(snapshot.get(k)!=v for k,v in fields.items()):
        raise ValueError('Snapshot identity/count/closure constants changed')
    if set(snapshot.get('files',{}))!={name+'.py' for name in full}:
        raise ValueError('Frozen import closure differs from trusted git inventory')
    actual_files = set(p.name for p in folder.iterdir())
    cache_dir = folder/'__pycache__'
    if cache_dir.is_dir() and not cache_dir.is_symlink() and not any(cache_dir.iterdir()):
        actual_files.discard('__pycache__')
    if actual_files!=set(snapshot['files']):
        raise ValueError('Runtime file set changed')
    for name in sorted(full):
        path = folder/f'{name}.py'
        entry = dict(repo_path=f'scripts/diap/{name}.py',
            sha256=hashlib.sha256(cache[name]).hexdigest(),
            git_blob_oid=git('rev-parse',f'{REV}:scripts/diap/{name}.py').decode().strip(),
            engine_member=name in engine,engine_closure_member=name in core)
        if path.is_symlink() or not path.is_file() or path.resolve().parent!=folder.resolve():
            raise ValueError(f'Untrusted physical module path: {path}')
        if snapshot['files'][path.name]!=entry or sha(path)!=entry['sha256']:
            raise ValueError(f'Runtime blob differs from trusted git object: {name}')
    if snapshot.get('full_closure_sha256')!=digest(snapshot['files']):
        raise ValueError('Full closure digest changed')


def extract(engine,engine_closure,full,cache):
    OUT.mkdir(parents=False,exist_ok=False)
    folder = OUT/'runtime/scripts/diap'
    folder.mkdir(parents=True)
    files = {}
    for name in sorted(full):
        path = folder/f'{name}.py'
        with path.open('xb') as stream:
            stream.write(cache[name])
        files[path.name] = dict(repo_path=f'scripts/diap/{name}.py',sha256=sha(path),
            git_blob_oid=git('rev-parse',f'{REV}:scripts/diap/{name}.py').decode().strip(),
            engine_member=name in engine,engine_closure_member=name in engine_closure)
    snapshot = dict(revision=REV,engine_sha256=ENGINE_SHA,engine_closure_sha256=ENGINE_CLOSURE_SHA,
        engine_count=len(engine),engine_closure_count=len(engine_closure),
        full_closure_count=len(full),auxiliary_names=sorted(full-engine_closure),files=files)
    snapshot['full_closure_sha256'] = digest(files)
    write_json(OUT/'snapshot.json',snapshot)
    return snapshot


def prepare():
    engine,engine_closure,full,cache = inventory()
    selected = selected_base()
    snapshot = extract(engine,engine_closure,full,cache)
    write_json(OUT/'selected_base.json',selected)
    write_json(OUT/'package_imports.json',package_imports())
    command = [sys.executable,'-I','-B',str(BASE/'s5_1734_frozen_worker.py'),
        str(OUT/'runtime/scripts/diap'),str(OUT/'selected_base.json'),str(OUT/'snapshot.json'),
        str(OUT/'package_imports.json')]
    output = subprocess.check_output(command,cwd=OUT,text=True)
    generated = json.loads(output)
    write_json(OUT/'descriptors.json',generated)
    wrappers = {str(p.relative_to(ROOT)):sha(p) for p in sorted(BASE.glob('s5_1734_frozen_*.py'))}
    manifest = dict(status='PREPARATION_ONLY_DENIED',opening=39,nomer=1734,
        canonical_base_hash=BASE_HASH,engine_sha256=ENGINE_SHA,
        runtime_snapshot_sha256=sha(OUT/'snapshot.json'),wrappers_sha256=wrappers,
        bootstrap_manifest_sha256=sha(OUT/'package_imports.json'),
        descriptors_sha256=sha(OUT/'descriptors.json'),neighbour_hashes=list(EXPECTED),
        selected_base_sha256=sha(OUT/'selected_base.json'),size=.74,K=20,
        versions={n:version(n) for n in ('numpy','pandas','pyarrow','numba')},
        routing=routing_plan(ROOT,OUT/'runtime'),r_proof_sha256=None,
        independent_verdict_sha256=None,parent_signature=None,routing_approval=None,
        canonical_permission_commit=None,canonical_21_lock_commit=None,
        goal_csv=dict(path='docs/plany/diap/celi_chestnyj.csv',
            sha256=sha(ROOT/'docs/plany/diap/celi_chestnyj.csv')),
        future_r_trace=future_r_trace(),
        market_calls=0,native_guard_invoked=False,permission_issued=False)
    write_json(OUT/'manifest.json',manifest)
    verify_snapshot()


def verify_snapshot():
    snapshot = json.loads((OUT/'snapshot.json').read_text())
    manifest = json.loads((OUT/'manifest.json').read_text())
    folder = OUT/'runtime/scripts/diap'
    validate_manifest_constants(manifest)
    validate_runtime(folder,snapshot)
    for name,key in [('snapshot','runtime_snapshot_sha256'),('descriptors','descriptors_sha256'),
            ('selected_base','selected_base_sha256'),('package_imports','bootstrap_manifest_sha256')]:
        if sha(OUT/f'{name}.json')!=manifest[key]:
            raise ValueError(f'Prepared metadata changed: {name}')
    if (OUT/'runtime/.git').exists() or any(p.is_symlink() for p in OUT.rglob('*')):
        raise ValueError('Preparation must not install git or source/data links')
    validate_bundle_bindings(manifest)
    if sha(OUT/'manifest.json')!=PREP03_MANIFEST_SHA:
        raise ValueError('Immutable original03 manifest changed')
    print(json.dumps(dict(status='SNAPSHOT PASS',engine=snapshot['engine_count'],
        engine_closure=snapshot['engine_closure_count'],full_closure=snapshot['full_closure_count'],
        neighbours=len(manifest['neighbour_hashes']),market_calls=0,
        routing=manifest['routing']['status']),sort_keys=True))


def validate_manifest_constants(manifest):
    fixed = dict(status='PREPARATION_ONLY_DENIED',opening=39,nomer=1734,
        canonical_base_hash=BASE_HASH,engine_sha256=ENGINE_SHA,size=.74,K=20,
        neighbour_hashes=list(EXPECTED),market_calls=0,native_guard_invoked=False,
        permission_issued=False,routing_approval=None,r_proof_sha256=None,
        independent_verdict_sha256=None,parent_signature=None,
        canonical_permission_commit=None,canonical_21_lock_commit=None)
    if any(manifest.get(key)!=value for key,value in fixed.items()):
        raise ValueError('Fixed preparation manifest constants changed')
    wrappers = {f'docs/plany/diap/krugi/{n}':value for n,value in PREP03_WRAPPERS.items()}
    if manifest.get('wrappers_sha256')!=wrappers:
        raise ValueError('Original03 wrapper attribution changed')
    routing = manifest.get('routing',{})
    allowlist = [str(ROOT/'docs/plany/diap/cel/vorota_zamok.csv')]
    if routing.get('status')!='UNAPPROVED' or routing.get('callback_allowlist')!=allowlist:
        raise ValueError('Routing status/commit allowlist changed')
    if routing.get('canonical_root')!=str(ROOT):
        raise ValueError('Canonical root changed')


def validate_bundle_bindings(manifest):
    selected = json.loads((OUT/'selected_base.json').read_text())
    generated = json.loads((OUT/'descriptors.json').read_text())
    packages = json.loads((OUT/'package_imports.json').read_text())
    validate_descriptors(generated)
    validate_selected(selected)
    validate_packages(packages)
    if selected['opisanie']!=generated['base'] or generated.get('base_hash')!=BASE_HASH:
        raise ValueError('Selected/canonical base binding changed')
    if generated.get('engine_sha256')!=ENGINE_SHA or generated.get('market_calls')!=0:
        raise ValueError('Generated engine/market binding changed')
    if generated.get('native_guard_invoked') is not False or generated.get('package_imports')!=packages:
        raise ValueError('Generated guard/bootstrap binding changed')
    versions = {name:item['version'] for name,item in packages['packages'].items()}
    if manifest.get('versions')!=versions:
        raise ValueError('Numerical-version manifest binding changed')
    roots = generated.get('natural_roots',{})
    if roots!={k:manifest['routing']['runtime_root'] for k in ('D_ROOT','RE_ROOT')}:
        raise ValueError('Native ROOT/route metadata binding changed')
    goal = dict(path='docs/plany/diap/celi_chestnyj.csv',
        sha256=sha(ROOT/'docs/plany/diap/celi_chestnyj.csv'))
    if manifest.get('goal_csv')!=goal:
        raise ValueError('Goal-file binding changed')


def validate_selected(selected):
    if selected.get('nomer')!='1734' or selected.get('hash')!=BASE_HASH or selected.get('sha_koda')!=ENGINE_SHA:
        raise ValueError('Selected native base identity changed')
    op = selected['opisanie']
    if digest(op)[:16]!=BASE_HASH or op.get('razmer')!=.74 or len(op.get('portfel',[]))!=20:
        raise ValueError('Selected complete canonical base changed')


def validate_descriptors(generated):
    base = generated['base']
    if hashlib.sha256(json.dumps(base,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:16]!=BASE_HASH:
        raise ValueError('Canonical base changed')
    neighbours = generated['neighbours']
    if tuple(item['hash'] for item in neighbours)!=EXPECTED:
        raise ValueError('Fixed21 neighbour set/order changed')
    for item in [dict(opisanie=base,hash=BASE_HASH),*neighbours]:
        op = item['opisanie']
        if op['razmer']!=.74 or len(op['portfel'])!=20:
            raise ValueError('Fixed size/K changed')
        actual = hashlib.sha256(json.dumps(op,ensure_ascii=False,sort_keys=True,
            separators=(',',':')).encode()).hexdigest()[:16]
        if actual!=item['hash']:
            raise ValueError('Canonical full description changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare',action='store_true')
    action.add_argument('--verify-snapshot',action='store_true')
    action.add_argument('--validate-authorization',action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.verify_snapshot:
        verify_snapshot()
    else:
        try:
            validate_authorization(json.loads((OUT/'manifest.json').read_text()))
        except PermissionError as error:
            print(str(error))
            return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
