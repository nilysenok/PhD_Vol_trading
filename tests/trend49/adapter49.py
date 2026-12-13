"""Private toy-only strict11 staging. No producer import occurs at collection."""
import hashlib, importlib, json, os, shutil, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
NEW=tuple('cel_'+x+'49.py' for x in ('grid','sel','run','select','doc','cmd'))
OVERLAYS=tuple('cel_'+x+'.py' for x in ('bd','cmdlate','sel25','vorota','wrt'))
OWNED=frozenset(NEW+OVERLAYS)
COUNTS={'raw_denied':0,'root_write_denied':0}
_GUARD_STATES=[]
_GUARD_RESTORES=[]

def _guard_replace(obj,name,value):
    _GUARD_RESTORES.append((obj,name,getattr(obj,name)))
    setattr(obj,name,value)

def deactivate_guards():
    for state in _GUARD_STATES:state['active']=False
    while _GUARD_RESTORES:
        obj,name,value=_GUARD_RESTORES.pop();setattr(obj,name,value)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_rows(payload,source,root=ROOT):
    rows=payload['rows'];seen={};source=Path(source).resolve()
    if len(rows)!=11:raise ValueError('exact11 required')
    for row in rows:
        path=Path(row['path']);name=path.name
        if path.is_absolute():
            if path.parent!=root/'scripts/trend':raise ValueError('canonical target')
        elif path.parts!=('scripts','trend',name):raise ValueError('canonical relative target')
        if name not in OWNED or name in seen:raise ValueError('owned11 uniqueness')
        physical=source/name
        if physical.resolve().parent!=source or physical.is_symlink():raise ValueError('private source escape')
        if Path(row['source']).resolve()!=physical.resolve():raise ValueError('private source identity')
        if sha(physical)!=row['after']:raise ValueError('private source changed')
        before=row['before']
        if name in NEW and before is not None:raise ValueError('new file before')
        if name in OVERLAYS and before!=sha(root/'scripts/trend'/name):raise ValueError('overlay before drift')
        seen[name]=row
    if set(seen)!=OWNED:raise ValueError('owned11 omission')
    return seen

def install_guards():
    """Deny real market payload and ROOT mutations before financial imports."""
    state={'active':True};_GUARD_STATES.append(state)
    protected=(ROOT,ROOT.parent/'PhD_Vol_trading')
    temporary=(Path('/tmp').resolve(),Path(tempfile.gettempdir()).resolve())
    payload={'.csv','.parquet','.feather','.arrow','.npy','.npz','.pkl','.pickle','.h5'}
    def pathof(value):
        return Path(os.fsdecode(value)).resolve() if isinstance(value,(str,bytes,os.PathLike)) else None
    def raw(value):
        if not state['active']:return
        p=pathof(value)
        if p is not None and p.suffix.lower() in payload:
            if any(p.is_relative_to(r) for r in protected) or not any(p.is_relative_to(r) for r in temporary):
                COUNTS['raw_denied']+=1;raise PermissionError('toy49 real payload denied: '+str(p))
    def write(value):
        if not state['active']:return
        p=pathof(value)
        if p is not None and any(p.is_relative_to(r) for r in protected):
            COUNTS['root_write_denied']+=1;raise PermissionError('toy49 ROOT write denied: '+str(p))
    def audit(event,args):
        if event=='open':
            mode=args[1];flag=args[2] if len(args)>2 else 0
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flag,int) and bool(flag&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
            (write if writing else raw)(args[0])
        elif event in ('os.remove','os.rmdir','os.mkdir','os.rename','os.replace','os.symlink','os.link'):
            for value in args[:2]:write(value)
    sys.addaudithook(audit)
    import pandas as pd
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    def checked(fn):
        def call(source,*a,**kw):
            for item in source if isinstance(source,(list,tuple)) else [source]:raw(item)
            return fn(source,*a,**kw)
        return call
    for obj,names in ((pd,('read_parquet','read_csv')),(pq,('read_table','read_pandas','read_schema','read_metadata','ParquetFile','ParquetDataset')),(ds,('dataset',))):
        for name in names:
            if hasattr(obj,name):_guard_replace(obj,name,checked(getattr(obj,name)))
    old_df_write=pd.DataFrame.to_parquet
    def df_write(frame,path=None,*a,**kw):write(path);return old_df_write(frame,path,*a,**kw)
    _guard_replace(pd.DataFrame,'to_parquet',df_write)
    def checked_write(fn,key):
        def call(table,where=None,*a,**kw):
            write(where if where is not None else kw.get(key))
            if where is None:return fn(table,*a,**kw)
            return fn(table,where,*a,**kw)
        return call
    _guard_replace(pq,'write_table',checked_write(pq.write_table,'where'))
    _guard_replace(pq,'write_to_dataset',checked_write(pq.write_to_dataset,'root_path'))
    _guard_replace(ds,'write_dataset',checked_write(ds.write_dataset,'base_dir'))
    old_writer=pq.ParquetWriter
    def writer(where,*a,**kw):write(where);return old_writer(where,*a,**kw)
    _guard_replace(pq,'ParquetWriter',writer)
    return raw,write

PROOF_REL=Path('docs/plany/trend/proverki/source49')
SCOPE_SHA='1ff60a234b0f75bd0a994c8d3ed933ab953f07f9a0c3ed211b035e3ebd9024ca'
FILES_SHA='e7cd9db5e724a91ae97f862dc4fc539b7c516b7848944893191088f6ed57eb22'
SOURCE_SHA='5e045591f99d04a3d20f014482fa571d04e0672c38bb05741ad13aeb0ca9be50'


def _regular(root,relative):
    p=Path(root)/relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts or p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('canonical source authority path/regular-file confinement')
    return p


def source_authority(root=ROOT):
    """Cold ROOT authority. Historical absolute locators are never followed."""
    root=Path(root);proof=root/PROOF_REL
    if sha(_regular(root,str(PROOF_REL/'ROOT_SCOPE.json')))!=SCOPE_SHA:raise ValueError('portable source scope pin')
    scope=json.loads((proof/'ROOT_SCOPE.json').read_text())
    if sha(_regular(root,str(PROOF_REL/'FILES_EXECUTED.json')))!=FILES_SHA:raise ValueError('historical FILES pin')
    if sha(_regular(root,str(PROOF_REL/'SOURCE_EXECUTED.json')))!=SOURCE_SHA:raise ValueError('historical SOURCE pin')
    rows=json.loads((proof/'FILES_EXECUTED.json').read_text());source=json.loads((proof/'SOURCE_EXECUTED.json').read_text())
    recorded=Path(rows['ROOT']);current={};before={}
    for row in rows['rows']:
        rel=str(Path(row['path']).relative_to(recorded));name=Path(rel).name
        if Path(rel).parts!=('scripts','trend',name) or name not in OWNED or rel in current:raise ValueError('exact11 historical owned targets')
        current[rel]=row['after']
        if row['before'] is not None:before[rel]=row['before']
    if len(current)!=11 or set(Path(r).name for r in current)!=OWNED:raise ValueError('owned11 omission')
    protected={str(Path(k).relative_to(recorded)):v for k,v in rows['protected'].items()}
    if len(protected)!=383 or len(before)!=5 or set(before)!={'scripts/trend/'+n for n in OVERLAYS}:raise ValueError('before5/protected383')
    if current!=scope['current_files'] or protected!=scope['protected383']:raise ValueError('portable/historical role drift')
    if {r:v['sha256'] for r,v in scope['before5'].items()}!=before:raise ValueError('historical before roles')
    if {Path(k).name:v for k,v in source['source_files'].items()}!={Path(k).name:v for k,v in current.items()}:raise ValueError('SOURCE/FILES code identities')
    if scope['historical_FILES_sha256']!=FILES_SHA or scope['historical_SOURCE_sha256']!=SOURCE_SHA:raise ValueError('historical source roles')
    baseline=json.loads((HERE/'OLD_SOURCE_PINS.json').read_text())
    if sha(HERE/'OLD_SOURCE_PINS.json')!=scope['old_source_pins_sha256']:raise ValueError('old388 authority')
    if baseline!={**{Path(k).name:v for k,v in protected.items()},**{Path(k).name:v for k,v in before.items()}}:raise ValueError('old388 decomposition')
    for rel,h in {**protected,**current}.items():
        if sha(_regular(root,rel))!=h:raise ValueError('current/protected source drift: '+rel)
    for rel,item in scope['before5'].items():
        if sha(_regular(root,item['snapshot']))!=item['sha256']:raise ValueError('before5 snapshot drift')
    return scope


def load(staging):
    """Installed default uses portable exact code proof, never leftover private TMP."""
    scope=source_authority();baseline=json.loads((HERE/'OLD_SOURCE_PINS.json').read_text())
    source=ROOT/'scripts/trend';private=os.environ.get('TREND49_SOURCE')
    if private:
        if os.environ.get('TREND49_PURE_GO')!='1':raise RuntimeError('explicit private toy GO required')
        source=Path(private).resolve();mf=source/'FILES.json'
        if os.environ.get('TREND49_FILES_SHA')!=FILES_SHA or sha(mf)!=FILES_SHA:raise ValueError('private reviewed SOURCE manifest pin')
        for row in json.loads(mf.read_text())['rows']:
            name=Path(row['path']).name;candidate=source/name
            if name not in OWNED or candidate.is_symlink() or candidate.resolve().parent!=source or Path(row['source']).resolve()!=candidate.resolve() or sha(candidate)!=row['after']:raise ValueError('private exact code identity')
    install_guards();staging=Path(staging);staging.mkdir()
    for name in baseline:
        rel='scripts/trend/'+name
        physical=ROOT/scope['before5'][rel]['snapshot'] if rel in scope['before5'] else ROOT/rel
        shutil.copyfile(physical,staging/name)
        if sha(staging/name)!=baseline[name]:raise ValueError('old source restoration differs')
    for name in OWNED:shutil.copyfile(source/name,staging/name)
    for rel,h in scope['current_files'].items():
        if sha(staging/Path(rel).name)!=h:raise ValueError('current overlay staging differs')
    conflicts=[n for n in sys.modules if n.startswith('cel_')]
    if conflicts:raise RuntimeError('financial modules imported before guarded staging: '+repr(conflicts))
    sys.path.insert(0,str(staging))
    modules={k:importlib.import_module(n) for k,n in {
        'G':'cel_grid49','S':'cel_sel49','RUN':'cel_run49','PICK':'cel_select49',
        'DOC':'cel_doc49','CMD':'cel_cmd49','D':'cel_dannye','M':'cel_metr',
        'U':'cel_unit44','R':'cel_run','R9':'cel_run9','R13':'cel_run13',
        'A48':'cel_sel48','G48':'cel_grid48','S12':'cel_sel12'}.items()}
    for name in OWNED:
        mod=sys.modules.get(name[:-3])
        if mod is not None and Path(mod.__file__).resolve()!=staging/name:raise ValueError('wrong source module')
    def postcheck():
        source_authority()
        for rel,h in scope['current_files'].items():
            if sha(source/Path(rel).name)!=h or sha(staging/Path(rel).name)!=h:raise ValueError('actual/staged source post drift')
    return modules,postcheck
