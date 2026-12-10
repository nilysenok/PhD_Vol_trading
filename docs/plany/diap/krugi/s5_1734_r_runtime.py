"""Stdlib-only frozen runtime/cache bootstrap. No price, CEL or V operations."""
import copy
import hashlib
import importlib
from importlib.metadata import version
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import site
import sys
from types import SimpleNamespace

from s5_1734_frozen_prepare import inventory,git,validate_runtime,validate_packages
from s5_1734_frozen_contract import REV,ENGINE_SHA,ENGINE_CLOSURE_SHA,digest as json_digest
from s5_1734_r_artifacts import durable_json,sha_file,sha_json

NUMBA_KEYS = {'NUMBA_CACHE_DIR','NUMBA_DISABLE_JIT'}


def prepare_source(root):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    folder = root/'scripts/diap'
    folder.mkdir(parents=True)
    engine,core,full,cache = inventory()
    files = {}
    for name in sorted(full):
        path = folder/f'{name}.py'
        with path.open('xb') as stream:
            stream.write(cache[name])
        files[path.name] = dict(repo_path=f'scripts/diap/{name}.py',sha256=sha_file(path),
            git_blob_oid=git('rev-parse',f'{REV}:scripts/diap/{name}.py').decode().strip(),
            engine_member=name in engine,engine_closure_member=name in core)
    snapshot = dict(revision=REV,engine_sha256=ENGINE_SHA,engine_closure_sha256=ENGINE_CLOSURE_SHA,
        engine_count=31,engine_closure_count=32,full_closure_count=len(full),
        auxiliary_names=sorted(full-core),files=files,full_closure_sha256=json_digest(files))
    validate_runtime(folder,snapshot)
    return snapshot


def cache_files(cache):
    cache = Path(cache)
    if not cache.is_dir() or cache.is_symlink() or any(p.is_symlink() for p in cache.rglob('*')):
        raise ValueError('Linked cache path/file is forbidden')
    return {str(p.relative_to(cache)):sha_file(p) if p.is_file() else 'directory'
        for p in sorted(cache.rglob('*'))}


def context_defaults():
    wanted = {'numpy','pandas','pyarrow','numba','llvmlite'}
    versions = {}
    for distribution in distributions(path=[str(Path(site.getusersitepackages()).resolve())]):
        name = (distribution.metadata.get('Name') or '').lower().replace('_','-')
        if name in wanted:
            if name in versions:
                raise ValueError(f'Ambiguous external version metadata:{name}')
            versions[name] = distribution.version
    if set(versions)!=wanted:
        raise ValueError('Missing approved external package metadata')
    return dict(python=platform.python_version(),machine=platform.machine(),system=platform.system(),
        versions=versions)


def validate_numba_environment(cache,environ):
    expected = dict(NUMBA_CACHE_DIR=str(Path(cache).resolve()),NUMBA_DISABLE_JIT='0')
    inherited = {k:v for k,v in environ.items() if k.startswith('NUMBA_')}
    if set(inherited)-NUMBA_KEYS or any(inherited[k]!=expected[k] for k in inherited):
        raise ValueError('Unknown/changed inherited NUMBA override')
    if (Path.cwd()/'.numba_config.yaml').exists():
        raise ValueError('Numba config-file fallback is forbidden')
    return expected


def configure_numba(cache,phase,cold_manifest=None,environ=None,context=None):
    if phase not in ('COLD','R_ONLY','SYNTHETIC_WARM'):
        raise ValueError('Unknown cache phase')
    cache = Path(cache).absolute()
    if cache.is_symlink() or any(p.is_symlink() for p in cache.parents):
        raise ValueError('Cache must have physical nonsymlink parents')
    original = dict(os.environ if environ is None else environ)
    expected = validate_numba_environment(cache,original)
    defaults = context_defaults()
    requested = context or {}
    if any(key in requested and requested[key]!=value for key,value in defaults.items()):
        raise ValueError('Pinned package/platform context differs from installed defaults')
    context = dict(defaults,**requested)
    if phase=='SYNTHETIC_WARM':
        if not cold_manifest or cold_manifest.get('phase')!='COLD' or cold_manifest.get('synthetic') is not True:
            raise ValueError('Warm phase requires an explicit synthetic cold proof')
        if cold_manifest.get('context')!=context or cold_manifest.get('cache')!=str(cache.resolve()):
            raise ValueError('Warm cache fixture/source/libs/CPU context mismatch')
        if cache_files(cache)!=cold_manifest.get('files'):
            raise ValueError('Warm cache differs from exact hashed cold output')
    else:
        cache.mkdir(parents=True,exist_ok=False)
        if cache_files(cache):
            raise ValueError('Cold/R cache must begin empty')
    original.update(expected)
    return dict(cache=str(cache.resolve()),phase=phase,context=context,env=original,
        numba_env=expected,initial_files=cache_files(cache))


def effective_options(numba,llvmlite):
    return dict(CACHE_DIR=str(Path(numba.config.CACHE_DIR).resolve()),
        DISABLE_JIT=bool(numba.config.DISABLE_JIT),CPU_NAME=numba.config.CPU_NAME,
        CPU_FEATURES=numba.config.CPU_FEATURES,OPT=int(numba.config.OPT),
        LOOP_VECTORIZE=int(numba.config.LOOP_VECTORIZE),SLP_VECTORIZE=int(numba.config.SLP_VECTORIZE),
        host_cpu=str(llvmlite.get_host_cpu_name()),host_features=llvmlite.get_host_cpu_features().flatten())


def validate_effective(native,cache_config):
    import numba
    import llvmlite.binding as llvm
    actual = effective_options(numba,llvm)
    if actual['DISABLE_JIT'] or actual['CACHE_DIR']!=cache_config['cache']:
        raise ValueError('Effective JIT/cache configuration changed')
    if actual['CPU_NAME'] is not None or actual['CPU_FEATURES'] is not None or actual['OPT']!=3:
        raise ValueError('Effective compiler/CPU target differs from native defaults')
    expected = cache_config['context'].get('effective')
    comparable = {k:v for k,v in actual.items() if k!='CACHE_DIR'}
    if cache_config['phase'] in ('R_ONLY','SYNTHETIC_WARM') and expected is None:
        raise ValueError('R/warm require independently pinned effective compiler options')
    if expected is not None and comparable!=expected:
        raise ValueError('Effective options do not match approved cold proof')
    options = {}
    for name,module in tuple(sys.modules.items()):
        if not name.startswith('c_'):
            continue
        for key,value in vars(module).items():
            target = getattr(value,'targetoptions',None)
            if target is not None:
                if target.get('fastmath',False) or target.get('parallel',False) or not target.get('nopython',True):
                    raise ValueError('Native dispatcher compiler options changed')
                options[name+'.'+key] = dict(target)
    return dict(effective=actual,dispatchers=options)


def audit_imports(runtime,snapshot):
    folder = (Path(runtime)/'scripts/diap').resolve()
    validate_runtime(folder,snapshot)
    sources = {}
    for name,module in tuple(sys.modules.items()):
        if name!='c' and not name.startswith(('c_','luchshij_c')):
            continue
        path = Path(module.__file__).resolve()
        if path.parent!=folder or path.name not in snapshot['files']:
            raise ValueError(f'Foreign current-engine module:{name}')
        if sha_file(path)!=snapshot['files'][path.name]['sha256']:
            raise ValueError(f'Imported source changed:{name}')
        sources[name] = dict(path=str(path),sha256=sha_file(path))
    return sources


def bootstrap(runtime,snapshot,packages,cache_config):
    """Called only INSIDE a fresh -I-B process; native modules are not IPC data."""
    if any(n=='c' or n.startswith(('c_','luchshij_c')) for n in sys.modules):
        raise RuntimeError('Fresh local-module cache required')
    if any(n in sys.modules for n in ('numpy','pandas','pyarrow','numba')):
        raise RuntimeError('Numerical imports occurred before stdlib preflight')
    folder = Path(runtime)/'scripts/diap'
    validate_runtime(folder,snapshot)
    external = validate_packages(packages)
    actual_cache = cache_files(cache_config['cache'])
    if cache_config['phase'] in ('COLD','R_ONLY'):
        if cache_config['initial_files']!={} or actual_cache!={}:
            raise ValueError('Cold/R cache changed before numerical import')
    elif cache_config['phase']!='SYNTHETIC_WARM' or actual_cache!=cache_config['initial_files']:
        raise ValueError('Unapproved or changed synthetic warm cache')
    expected_env = validate_numba_environment(cache_config['cache'],os.environ)
    if {k:v for k,v in os.environ.items() if k.startswith('NUMBA_')}!=expected_env:
        raise ValueError('Launcher must install exact NUMBA environment before import')
    if Path(cache_config['cache']).resolve() in folder.resolve().parents or folder.resolve() in Path(cache_config['cache']).resolve().parents:
        raise ValueError('Numba cache must be outside frozen source tree')
    sys.path.append(str(external))
    sys.path.insert(0,str(folder.resolve()))
    modules = dict(D='c_dannye',E='c_dvizhok',I='c_ispolnenie',P='c_pokazateli',
        V='c_variant',CP='c_portfel',SR='c_ryad_signala',SG='c_signaly',ST='c_stress',RE='c_reestr')
    native = SimpleNamespace(**{key:importlib.import_module(name) for key,name in modules.items()})
    native.runtime_root,native.runtime_snapshot = Path(runtime),snapshot
    native.runtime_proof = dict(imports=audit_imports(runtime,snapshot),
        compiler=validate_effective(native,cache_config))
    roots = (native.D.ROOT.resolve(),native.RE.ROOT.resolve())
    if native.D.sha_koda()!=ENGINE_SHA or any(root!=Path(runtime).resolve() for root in roots):
        raise ValueError('Native SHA/ROOT does not match frozen runtime')
    return native


def cache_manifest(config,native,fixture_sha256):
    compiler = validate_effective(native,config)
    context = copy.deepcopy(config['context'])
    context['effective'] = {k:v for k,v in compiler['effective'].items() if k!='CACHE_DIR'}
    context['fixture_sha256'] = fixture_sha256
    return dict(phase=config['phase'],synthetic=config['phase']!='R_ONLY',cache=config['cache'],
        context=context,files=cache_files(config['cache']),compiler=compiler)
