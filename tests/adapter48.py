"""Explicit staging imports; canonical tests never default to leftover TMP."""
import importlib
import importlib.abc
import importlib.util
import os
import hashlib,json,tempfile
import sys
from pathlib import Path
ROOT=Path(os.environ.get('TREND48_TEST_ROOT',Path(__file__).resolve().parents[1])).resolve()
SOURCE=Path(os.environ.get('TREND48_SOURCE',ROOT/'scripts/trend')).resolve()
OVERLAY=frozenset(('cel_grid48','cel_sel48','cel_select48','cel_run48','cel_doc48',
                  'cel_cmd48','cel_bd','cel_cmdlate','cel_sel25','cel_vorota','cel_wrt'))


# Opt-in only for the parent-authorized toy stage, never the later genuine fullcopy.
# Installed before loading any producer48/financial module.
def _install_pure_guards():
    temporary=(Path('/tmp').resolve(),Path(tempfile.gettempdir()).resolve())
    protected=(ROOT,(ROOT.parent/'PhD_Vol_trading').resolve())
    def protected_write(p):return any(p.is_relative_to(base) for base in protected)
    def pathof(value):
        if isinstance(value,(str,bytes,os.PathLike)):
            return Path(os.fsdecode(value)).resolve()
        return None
    def in_temp(p):return any(p.is_relative_to(base) for base in temporary)
    def raw_read(value):
        p=pathof(value)
        if p is None:return
        if p.is_relative_to(ROOT):
            rel=p.relative_to(ROOT)
            if p.suffix.lower() in ('.parquet','.feather','.arrow','.npy','.npz','.h5'):
                raise PermissionError('pure48 ROOT real dataset read denied: '+str(p))
            if p.suffix.lower() in ('.csv','.json') and not str(rel).startswith(('docs/plany/trend/','scripts/','tests/','.claude/')):
                raise PermissionError('pure48 ROOT market/book read denied: '+str(p))
        elif p.suffix.lower() in ('.parquet','.feather','.arrow','.npy','.npz','.h5','.csv') and not in_temp(p):
            raise PermissionError('pure48 external dataset read denied: '+str(p))
    def audit(event,args):
        if event=='open':
            p=pathof(args[0])
            if p is None:return
            mode=args[1];flag=args[2] if len(args)>2 else 0
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flag,int) and bool(flag&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
            if writing and protected_write(p):raise PermissionError('pure48 ROOT write denied: '+str(p))
            if not writing:raw_read(p)
        elif event in ('os.remove','os.rmdir','os.mkdir','os.rename','os.replace','os.symlink','os.link'):
            for value in args[:2]:
                p=pathof(value)
                if p is not None and protected_write(p):raise PermissionError('pure48 ROOT mutation denied: '+str(p))
    sys.addaudithook(audit)
    import pandas as pd
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    def checked(fn):
        def call(source,*a,**kw):
            if isinstance(source,(list,tuple)):
                for item in source:raw_read(item)
            else:raw_read(source)
            return fn(source,*a,**kw)
        return call
    pd.read_parquet=checked(pd.read_parquet);pd.read_csv=checked(pd.read_csv)
    for name in ('read_table','read_pandas','read_schema','read_metadata','ParquetFile','ParquetDataset'):
        if hasattr(pq,name):setattr(pq,name,checked(getattr(pq,name)))
    ds.dataset=checked(ds.dataset)
    def write_target(value):
        p=pathof(value)
        if p is not None and protected_write(p):raise PermissionError('pure48 native ROOT write denied: '+str(p))
    old_df_write=pd.DataFrame.to_parquet
    def df_write(frame,path=None,*a,**kw):write_target(path);return old_df_write(frame,path,*a,**kw)
    pd.DataFrame.to_parquet=df_write
    def table_write(fn,key):
        def call(table,where=None,*a,**kw):
            target=where if where is not None else kw.get(key);write_target(target)
            if where is None:return fn(table,*a,**kw)
            return fn(table,where,*a,**kw)
        return call
    pq.write_table=table_write(pq.write_table,'where')
    pq.write_to_dataset=table_write(pq.write_to_dataset,'root_path')
    ds.write_dataset=table_write(ds.write_dataset,'base_dir')
    old_writer=pq.ParquetWriter
    def writer(where,*a,**kw):write_target(where);return old_writer(where,*a,**kw)
    pq.ParquetWriter=writer
    return raw_read
PURE_READ_GUARD=_install_pure_guards() if os.environ.get('TREND48_PURE')=='1' else None
_PIN_CHECKED=False

EXECUTED_SOURCE_FILES=ROOT/'docs/plany/trend/proverki/krug48/SOURCE12_FILES.json'
EXECUTED_FILES_SHA='ce45c9c08350194291644b8591ab30bedddf967b810f017db4ea184085fe71f9'
PREVIOUS_SOURCE_FILES=ROOT/'docs/plany/trend/proverki/krug48/CURRENT_META12_FILES.json'
PREVIOUS_FILES_SHA='5239eb203ab91a80fda20955854442416dafc27df3b6ca956b34489ee0c0c69c'
PREVIOUS_BINDING=ROOT/'docs/plany/trend/proverki/krug48/CURRENT_META12_BINDING.json'
PREVIOUS_BINDING_SHA='dbc6cf739a17d4d7b727e83825a00af7acc70ddb7e06ee621defc982e400ba87'
CANONICAL_SOURCE_FILES=ROOT/'docs/plany/trend/proverki/krug48/ACTIVE_SAVED_META12_FILES.json'
CANONICAL_FILES_SHA='543f71364948b4bd797959955647f55bd5a0c720ef9a507d79e45a1777cccafe'
CANONICAL_BINDING=ROOT/'docs/plany/trend/proverki/krug48/ACTIVE_SAVED_META12_BINDING.json'
CANONICAL_BINDING_SHA='184c2256efc9cab5795d4b6c154fd0b0d1c7ee38db0eb2b77ed095032b167386'
OWNED_SOURCE12=frozenset(name+'.py' for name in (*OVERLAY,'cel_resume48'))
READER_CHANGED4=frozenset('scripts/trend/'+n for n in ('cel_run48.py','cel_cmd48.py','cel_select48.py','cel_doc48.py'))


def _owned_rows48(payload):
    rows=payload['rows'];seen={}
    if len(rows)!=12:raise ValueError('exact12 producer source rows required')
    for row in rows:
        rel=Path(row['path']);name=rel.name
        if rel.is_absolute():
            recorded=Path(payload['ROOT'])
            if rel.parent!=recorded/'scripts/trend':raise ValueError('absolute source ownership differs')
            rel=rel.relative_to(recorded)
        if rel.parts!=('scripts','trend',name) or name not in OWNED_SOURCE12 or name in seen:
            raise ValueError('exact12 owned canonical source paths required')
        seen[name]=dict(row,relative=str(rel))
    if set(seen)!=OWNED_SOURCE12:raise ValueError('source row omitted or substituted')
    return seen


def _check_source_pins():
    """Strict historical active12 plus exact reviewed current49 shared5 lineage.
    Raw absolute rows are mapped by their signed recorded ROOT, never followed
    as stale source paths. Private overrides still require their explicit pin.
    """
    global _PIN_CHECKED
    override=bool(os.environ.get('TREND48_SOURCE')) and SOURCE.resolve()!=(ROOT/'scripts/trend').resolve()
    if not override and os.environ.get('TREND48_FILES_SHA') not in (None,CANONICAL_FILES_SHA):
        raise ValueError('canonical ROOT source pin differs from reviewed fixture')
    expected=os.environ.get('TREND48_FILES_SHA') if override else CANONICAL_FILES_SHA
    if not expected:raise ValueError('explicit private12 SOURCE manifest SHA required')
    manifest=(SOURCE/('CURRENT_FILES12.json' if (SOURCE/'CURRENT_FILES12.json').exists() else 'FILES.json')) if override else CANONICAL_SOURCE_FILES
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=expected:raise ValueError('48 source manifest changed; explicit reviewed source pin required')
    rows=_owned_rows48(json.loads(manifest.read_text()))
    if not override:
        for path,h in ((EXECUTED_SOURCE_FILES,EXECUTED_FILES_SHA),(PREVIOUS_SOURCE_FILES,PREVIOUS_FILES_SHA),(PREVIOUS_BINDING,PREVIOUS_BINDING_SHA),(CANONICAL_BINDING,CANONICAL_BINDING_SHA)):
            if hashlib.sha256(path.read_bytes()).hexdigest()!=h:raise ValueError('executed/previous/active metadata authority changed')
        binding=json.loads(CANONICAL_BINDING.read_text())
        if binding['executed_SOURCE_sha256']!=EXECUTED_FILES_SHA or binding['previous_FILES_sha256']!=PREVIOUS_FILES_SHA or binding['current_FILES_sha256']!=CANONICAL_FILES_SHA:
            raise ValueError('active metadata lineage differs')
        previous=_owned_rows48(json.loads(PREVIOUS_SOURCE_FILES.read_text()))
        changed={rows[n]['relative']:{'before':previous[n]['after'],'after':rows[n]['after']} for n in rows if previous[n]['after']!=rows[n]['after']}
        if set(changed)!=READER_CHANGED4 or binding['changed_files']!=changed:raise ValueError('active revision must change exactly four metadata readers')
        unchanged={rows[n]['relative']:rows[n]['after'] for n in rows if previous[n]['after']==rows[n]['after']}
        if len(unchanged)!=8 or binding['unchanged_other8']!=unchanged:raise ValueError('active revision other8 changed')
    # Historical active12 stays immutable; only authenticated current49 shared5
    # endpoints are resolved through the separately pinned canonical lineage.
    current_shared5={}
    scope_path=ROOT/'docs/plany/trend/proverki/source49/ROOT_SCOPE.json'
    if not override and (scope_path.exists() or scope_path.is_symlink()):
        helper=ROOT/'tests/trend49/adapter49.py'
        if helper.is_symlink() or hashlib.sha256(helper.read_bytes()).hexdigest()!='5b9c6852db577e98171e092a5e7cb38018e082edca69925b45a9091c0f42e2e5':
            raise ValueError('canonical49 metadata helper identity differs')
        from trend49 import adapter49 as bridge49
        if Path(bridge49.__file__).resolve()!=helper.resolve():raise ValueError('canonical49 metadata helper origin differs')
        scope=bridge49.source_authority(ROOT)
        shared5=frozenset('scripts/trend/'+n for n in ('cel_bd.py','cel_cmdlate.py','cel_sel25.py','cel_vorota.py','cel_wrt.py'))
        if set(scope['before5'])!=shared5:raise ValueError('exact shared5 lineage required')
        for rel in shared5:
            name=Path(rel).name
            if scope['before5'][rel]['sha256']!=rows[name]['after']:
                raise ValueError('historical48/current49 before lineage differs: '+name)
            current_shared5[name]=scope['current_files'][rel]
    for name,row in rows.items():
        candidate=SOURCE/name if override else ROOT/row['relative']
        if candidate.resolve().parent!=SOURCE.resolve():raise ValueError('source symlink/path escape')
        if override and Path(row['source']).resolve()!=candidate.resolve():raise ValueError('private source row identity differs')
        if hashlib.sha256(candidate.read_bytes()).hexdigest()!=current_shared5.get(name,row['after']):raise ValueError('48 source file drift: '+name)
    _PIN_CHECKED=True


class ExplicitSource(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if '.' in name:return None
        candidate=SOURCE/(name+'.py')
        if candidate.is_file():return importlib.util.spec_from_file_location(name,candidate)
        if name in OVERLAY or (name.startswith('cel_') and name.endswith('48')):raise ImportError('incomplete explicit48 source: '+str(candidate))
        return None


if os.environ.get('TREND48_SOURCE'):
    for name in OVERLAY:
        old=sys.modules.get(name)
        if old is not None and Path(old.__file__).resolve().parent!=SOURCE:
            raise RuntimeError('fresh isolated process required for48 source: '+name)
    sys.meta_path.insert(0,ExplicitSource())
sys.path.insert(0,str(SOURCE));sys.path.append(str(ROOT/'scripts/trend'));sys.path.append(str(ROOT/'tests'))


def module(name):
    _check_source_pins()
    m=importlib.import_module(name)
    if (name in OVERLAY or name.endswith('48')) and Path(m.__file__).resolve().parent!=SOURCE:
        raise AssertionError('unexpected48 module source: '+name)
    return m


import pytest
@pytest.fixture(scope='session',autouse=True)
def source_frozen():
    _check_source_pins()
    yield
    global _PIN_CHECKED
    _PIN_CHECKED=False
    _check_source_pins()
