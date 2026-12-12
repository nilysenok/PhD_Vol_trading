"""Explicit installed-package file allowlist; never executes site/.pth files."""
import base64
import hashlib
import importlib.metadata as metadata
import importlib.abc
import importlib.machinery
import json
from pathlib import Path
import platform
import sys
import sysconfig

ENV_NAMES=('numpy','pandas','pyarrow','numba')


def package_policy():
    roots=set();files={};versions={name:metadata.version(name) for name in ENV_NAMES}
    for distribution in metadata.distributions():
        root=Path(distribution.locate_file('')).resolve()
        if root.name not in ('site-packages','dist-packages'):continue
        roots.add(str(root))
        for item in distribution.files or ():
            path=Path(distribution.locate_file(item)).resolve()
            if not path.is_relative_to(root) or not item.hash or item.hash.mode!='sha256':continue
            files[str(path)]=item.hash.value
    if not roots or not files:raise ValueError('Approved package RECORD inventory missing')
    return dict(roots=sorted(roots),files=files,versions=versions,
        stdlib=str(Path(sysconfig.get_path('stdlib')).resolve()),python=platform.python_version())


def _digest(path):
    return base64.urlsafe_b64encode(hashlib.sha256(Path(path).read_bytes()).digest()).decode().rstrip('=')


def approved_origin(origin,context):
    if origin in (None,'built-in','frozen'):return
    path=Path(origin).resolve();mirror=Path(context['mirror']).resolve();overlay=Path(context['overlay']).resolve()
    package=context['packages'];root=mirror.parent
    if path.is_relative_to(mirror) or path.is_relative_to(overlay):
        key=str(path.relative_to(root))
        if context['inventory'].get(key)!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Unqualified project module before import')
    elif any(path.is_relative_to(Path(p)) for p in package['roots']):
        if package['files'].get(str(path))!=_digest(path):
            raise ValueError('Unqualified external package before import')
    elif not path.is_relative_to(Path(package['stdlib'])) or 'site-packages' in path.parts:
        raise ValueError('Live/mixed module before import: '+str(path))


def original_alias(alias,origin,context):
    """An original logical module name must resolve to its exact mirror file."""
    paths=context['roles']['author']['code_sha256']
    expected={Path(name).stem:(Path(context['mirror'])/name).resolve() for name in paths}
    # Native modules are imported by top-level names; package submodules
    # such as pandas.io.parsers.c_parser_wrapper belong to their packages.
    if '.' in alias:return
    name=alias
    if name in expected:
        if origin is None or Path(origin).resolve()!=expected[name]:
            raise ValueError('Original alias has wrong exact mirror origin: '+alias)
    elif name.startswith(('c10','c11','c_')):
        raise ValueError('Unqualified original logical alias: '+alias)


class OriginGuard(importlib.abc.MetaPathFinder):
    def __init__(self,context):self.context=context

    def find_spec(self,fullname,path=None,target=None):
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        if spec is not None:
            original_alias(fullname,spec.origin,self.context)
            approved_origin(spec.origin,self.context)
        return spec


def module_audit(context):
    mirror=Path(context['mirror']).resolve();overlay=Path(context['overlay']).resolve()
    package=context['packages'];stdlib=Path(package['stdlib']).resolve();seen={}
    expected=context['inventory'];root=mirror.parent
    for alias,module in list(sys.modules.items()):
        origin=getattr(module,'__file__',None)
        original_alias(alias,origin,context)
        if not origin:
            if alias.startswith(('c10','c11','c_')):
                raise ValueError('Original module/alias lacks a qualified source origin: '+alias)
            continue
        path=Path(origin).resolve()
        if path.is_relative_to(mirror) or path.is_relative_to(overlay):
            relative=str(path.relative_to(root))
            if relative not in expected or hashlib.sha256(path.read_bytes()).hexdigest()!=expected[relative]:
                raise ValueError('Unqualified original/overlay module origin: '+alias)
            seen[alias]=str(path)
        elif any(path.is_relative_to(Path(p)) for p in package['roots']):
            if str(path) not in package['files'] or _digest(path)!=package['files'][str(path)]:
                raise ValueError('Wrong/unapproved package origin: '+alias)
            seen[alias]=str(path)
        elif path.is_relative_to(stdlib):
            if 'site-packages' in path.parts:raise ValueError('Unapproved site-package')
        else:raise ValueError('Live/mixed/unapproved module origin: '+alias+' '+str(path))
    for alias,module in list(sys.modules.items()):
        if alias.startswith(('c10','c11')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(mirror):
                raise ValueError('Original alias loaded from live project: '+alias)
    return seen


def initialize(context):
    import os
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode or not sys.flags.no_site:
        raise ValueError('Worker requires -I -B -S')
    package=context['packages']
    if platform.python_version()!=package['python']:raise ValueError('Python version differs')
    original=list(sys.path)
    stdlib=Path(package['stdlib']).resolve()
    if any('site-packages' in Path(p).parts for p in original):
        raise ValueError('Bootstrap unexpectedly executed site packages')
    sys.path[:]=[p for p in original if p and (Path(p).resolve().is_relative_to(stdlib) or p.endswith('.zip'))]
    sys.path.extend(package['roots'])
    mirror=Path(context['mirror'])
    sys.path.extend([str(Path(context['overlay'])),str(mirror/'docs/plany/diap/krugi'),
                     str(mirror/'scripts/diap'),str(mirror/'tests/diap')])
    os.environ['NUMBA_CACHE_DIR']=context['runtime_cache']
    sys.meta_path.insert(0,OriginGuard(context))
    from c109_provenance import environment
    if environment()!=context['environment']:
        raise ValueError('Native five-field environment differs')
    return module_audit(context)
