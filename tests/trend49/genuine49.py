"""Fresh49 genuine COPY mechanics. No model or raw-reader call at import."""
import builtins,csv,contextlib,hashlib,importlib,importlib.abc,importlib.util,io,json,os,pickle,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CEL_REL=Path('docs/plany/trend/cel')
BINDING_REL=Path('docs/plany/trend/proverki/train49/GENUINE49_COPY_BINDING.json')
PUBLIC_RF_REL=Path('docs/plany/trend/a_itog/stavka_dissertacii.csv')
PUBLIC_RF_SHA='6b220f114359893b50bd6e595f5ba1df8976d448998f999595f55d665dac06c7'
ANCHOR_REL=Path('docs/plany/trend/a_sprav/baza/daily_positions.parquet')
FACT_SOURCE_REL=Path('fastbt/rates/key_rate_cbr_vladelec.csv')
T003_REL=Path('docs/plany/trend/chest/reestr.csv')
ENGINE_REL=Path('moex_volatility/scripts/stage5c_extended_portfolio.py')
ENGINE_SHA='7e0e37361819011cc078961bbc479719f2efbf28017d59bedd45d11008c50b27'
COPY_CODE=frozenset(('tests/trend_copy48.py','tests/adapter_recovery48.py','tests/adapter48.py',
    'tests/trend_gate_fixture3839.py','tests/trend49/adapter49.py','tests/trend49/__init__.py',
    'tests/trend49/genuine49.py','tests/test_trend_cel49_genuine.py','tests/trend49/global_rates49.py'))
LATE_CODE=frozenset(('trend_copy48','adapter_recovery48','adapter48','trend_gate_fixture3839'))
ROLES=frozenset(('RUNTIME_MF','PARENT_GO','PARENT_ACTUAL','TERMINAL','RESULT','NATIVE_OUTCOME','PINS',
 'PRELAUNCH','UNIT_ACCEPTANCE','MARKET_FINGERPRINT','INPUTS','READS','RUNTIME_SOURCES','CLOSED_SOURCE_HASHES'))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def stat_only(path):
    s=Path(path).stat();return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)


def no_links_below(root,rel):
    p=Path(root)
    for component in Path(rel).parts:
        p=p/component
        if p.is_symlink():raise ValueError('genuine49 source/destination symlink component')
    return p


def regular(root,rel):
    root=Path(root).resolve();rel=Path(rel);p=no_links_below(root,rel)
    if rel.is_absolute() or '..' in rel.parts or p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root):
        raise ValueError('genuine49 explicit regular contained file required')
    return p


def check_t003_registry(root,binding):
    ref=binding.get('t003_registry',{})
    if set(ref)!={'path','sha256'} or ref['path']!=str(T003_REL) or binding['files'].get(str(T003_REL))!=ref['sha256']:raise ValueError('explicit authentic T003 registry role required')
    path=regular(root,T003_REL)
    if sha(path)!=ref['sha256']:raise ValueError('historical T003 registry SHA drift')
    with path.open(newline='') as handle:
        rows=csv.reader(handle);header=next(rows,[]);count=sum(1 for _ in rows)
    if count!=80 or not {'S3_sharpe','S4_sharpe'}.issubset(header):raise ValueError('historical T003 registry80/schema mismatch')


def same_copy(source,target,expected):
    source=Path(source);target=Path(target)
    if source.is_symlink() or not source.is_file() or sha(source)!=expected:raise ValueError('genuine49 source proof drift')
    if target.is_symlink():raise ValueError('genuine49 copied file is a symlink')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if not target.is_file() or sha(target)!=expected:raise ValueError('genuine49 existing COPY differs')
    else:
        with target.open('xb') as out,source.open('rb') as inp:shutil.copyfileobj(inp,out)
    if sha(target)!=expected:raise ValueError('genuine49 COPY SHA mismatch')
    return target


def approved_file(rel):
    """Role classification only; permission still requires an exact named SHA entry."""
    rel=Path(rel)
    if rel.is_absolute() or '..' in rel.parts:return False
    if rel.parts[:3]==('scripts','trend',rel.name):return rel.suffix=='.py'
    if rel in (PUBLIC_RF_REL,ENGINE_REL,T003_REL) or str(rel) in COPY_CODE:return True
    if rel.parts[:3]!=('docs','plany','trend'):return False
    if rel.is_relative_to(CEL_REL):return True  # DERIVED CEL, never ROOT/data/raw.
    if rel.is_relative_to(Path('docs/plany/trend/proverki')):return True
    return rel.parent==Path('docs/plany/trend') and rel.suffix=='.md'


def scope_digest(root):return sha(Path(root)/'docs/plany/trend/proverki/source49/ROOT_SCOPE.json')


def read_binding(root=ROOT,reads=None):
    from .adapter49 import source_authority
    root=Path(root).resolve();scope=source_authority(root)
    path=regular(root,BINDING_REL)
    payload=path.read_bytes();rel=path.relative_to(root)
    # Genuine evidence must have been installed/committed by the parent first.
    cp=subprocess.run(['git','-C',str(root),'show','HEAD:'+str(rel)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if cp.returncode or cp.stdout!=payload:raise ValueError('genuine49 prerequisite must be committed exact bytes')
    b=json.loads(payload)
    if b.get('kind')!='GENUINE49_COPY_BINDING_V1' or b.get('status')!='PARENT_ACCEPTED_ACTUAL_TRAIN49':raise ValueError('genuine49 actual finalized prerequisite missing')
    if type(b.get('actual_exit_code')) is not int or b['actual_exit_code']!=0:raise ValueError('genuine49 actual process must exit0')
    current={**scope['protected383'],**scope['current_files']}
    if b.get('source_before')!=current or b.get('source_after')!=current:raise ValueError('genuine49 frozen source before/after mismatch')
    if set(b.get('refs',{}))!=ROLES:raise ValueError('genuine49 exact finalized runtime/parent/PINS refs required')
    reverse={}
    for role,ref in b['refs'].items():reverse.setdefault(ref.get('path'),set()).add(role)
    if any(len(roles)>1 and roles!={'PARENT_GO','UNIT_ACCEPTANCE'} for roles in reverse.values()):raise ValueError('genuine49 distinct artifact roles except shared stage acceptance')
    files=b.get('files',{})
    if not isinstance(files,dict) or not files:raise ValueError('genuine49 no explicit derived/proof roster')
    if files.get(str(PUBLIC_RF_REL))!=PUBLIC_RF_SHA or files.get(str(ENGINE_REL))!=ENGINE_SHA:raise ValueError('genuine49 closed PUBLIC RF/old engine authority')
    for key in ('anchor_view','anchor_provenance','factual_rf','factual_provenance'):
        ref=b.get(key,{})
        if set(ref)!={'path','sha256'} or files.get(ref['path'])!=ref['sha256']:raise ValueError('genuine49 separately closed reference ref')
    ap=json.loads(regular(root,b['anchor_provenance']['path']).read_text())
    if ap.get('kind')!='GENUINE49_BOUNDED_HISTORICAL_ANCHOR_VIEW_V1' or ap.get('strict_upper')!='2026-01-01' or ap.get('materialized_ge_upper')!=0 or ap.get('original_payload_sha256','forbidden') is not None or ap.get('original_STAT_before')!=ap.get('original_STAT_after') or ap['snapshot']['sha256']!=b['anchor_view']['sha256']:raise ValueError('genuine49 closed anchor provenance')
    for key in ('train_rf','public_rf'):
        ref=b.get(key,{})
        if set(ref)!={'path','sha256'} or files.get(ref['path'])!=ref['sha256']:raise ValueError('genuine49 closed RF ref')
    if b['public_rf']!={'path':str(PUBLIC_RF_REL),'sha256':PUBLIC_RF_SHA}:raise ValueError('genuine49 RF roles may not be substituted')
    for r,h in files.items():
        if reads is not None:reads.append({'path':str(root/r),'operation':'prerequisite_SHA','role':'closed-derived/proof'})
        if not approved_file(r) or len(h)!=64 or sha(regular(root,r))!=h:raise ValueError('genuine49 named derived/proof file mismatch')
    for ref in b['refs'].values():
        if set(ref)!={'path','sha256'} or files.get(ref['path'])!=ref['sha256']:raise ValueError('genuine49 ref outside exact roster')
    terminal=json.loads(regular(root,b['refs']['TERMINAL']['path']).read_text())
    if terminal.get('stage')!='run8' or terminal.get('completed') is not True or terminal.get('frozen_before_after_exact') is not True or terminal.get('runtime_manifest_sha256')!=b['refs']['RUNTIME_MF']['sha256'] or terminal.get('source49_scope_sha256')!=scope_digest(root):raise ValueError('genuine49 actual finalized stage/source proof')
    fp=json.loads(regular(root,b['factual_provenance']['path']).read_text())
    if fp.get('kind')!='GENUINE49_BOUNDED_FACTUAL_RF_V1' or fp.get('strict_upper')!='2026-01-01' or fp.get('original_payload_sha256','forbidden') is not None or fp.get('original_STAT_before')!=fp.get('original_STAT_after') or fp['snapshot']['sha256']!=b['factual_rf']['sha256']:raise ValueError('genuine49 factual RF provenance')
    if ap.get('original_STAT_after')!=stat_only(root/ANCHOR_REL) or fp.get('original_STAT_after')!=stat_only(root/FACT_SOURCE_REL):raise ValueError('genuine49 reference RAW STAT drift; no RAW hash/read')
    mf=json.loads(regular(root,b['refs']['RUNTIME_MF']['path']).read_text());controls=mf.get('control_series_sha256',{})
    if mf.get('cap49')!=129 or len(controls)!=6:raise ValueError('genuine49 actual runtime cap/control6')
    if any(files.get(str(CEL_REL/name/'daily.parquet'))!=h for name,h in controls.items()):raise ValueError('genuine49 actual control6 absent/drift')
    needed=[CEL_REL/n for n in ('attempts49.jsonl','outcomes49.json','terminal_census49.json','control49.json',
       'selection49.csv','vol_krug49.json','reestr.csv')]+[CEL_REL.parent/'CEL_KRUG49.md']
    if any(str(p) not in files for p in needed):raise ValueError('genuine49 missing native saved-stage metadata')
    out=json.loads(regular(root,CEL_REL/'outcomes49.json').read_text())
    census=json.loads(regular(root,CEL_REL/'terminal_census49.json').read_text())
    if out.get('version')!='declared8-partial-family49-v1' or out.get('completed') is not True:raise ValueError('genuine49 fresh terminal outcome required')
    expected={k:v for k,v in out.items() if k!='completed'};expected['status']='TERMINAL_CENSUS_UNFINALIZED'
    if 'completed' in census or census!=expected:raise ValueError('genuine49 census mismatch')
    native=json.loads(regular(root,b['refs']['NATIVE_OUTCOME']['path']).read_text())
    result=json.loads(regular(root,b['refs']['RESULT']['path']).read_text())
    if native.get('kind')!='NATIVE49_PARTIAL_FAMILY_OUTCOME' or any(type(native.get(k)) is not int or native[k]!=8 for k in ('declared8','started8','terminal8')) or result.get('native_outcome')!=native:raise ValueError('genuine49 real normal native/result lineage')
    if native.get('completed_names')!=out['completed_names'] or native.get('completed_points')!=len(out['completed_names']) or native.get('valid_rows')!=len(out['completed_names']):raise ValueError('genuine49 real successful native count')
    if set(native.get('native8_or_partial',{}))!=set(out['completed_names']):raise ValueError('genuine49 native success set')
    for name,ref in native['native8_or_partial'].items():
        physical=str(CEL_REL/name/'daily.parquet')
        if files.get(physical)!=ref['sha256'] or b.get('logical_files',{}).get(ref['path'])!={'path':physical,'sha256':ref['sha256']}:raise ValueError('genuine49 exact original native-to-canonical roles')
    for name in out['completed_names']+[p['name'] for p in out['blocked_points']]:
        if not isinstance(name,str) or Path(name).name!=name or name in ('','.','..'):raise ValueError('genuine49 point path component')
    for name in out['completed_names']:
        if str(CEL_REL/name/'daily.parquet') not in files:raise ValueError('genuine49 actual completed native absent')
    for point in out['blocked_points']:
        if str(CEL_REL/point['name']/'daily.parquet') in files or (root/CEL_REL/point['name']/'daily.parquet').exists():raise ValueError('genuine49 blocked point may not have a native')
    token=hashlib.sha256(out['run_id'].encode()).hexdigest()[:16]
    receipt_rel=CEL_REL/('receipt49_'+token+'.json')
    if str(receipt_rel) not in files:raise ValueError('genuine49 physical scientific receipt missing')
    receipt=json.loads(regular(root,receipt_rel).read_text())
    if receipt['run_id']!=out['run_id'] or receipt['sourceSHA']!=out['sourceSHA'] or receipt['inputSHA']!=out['inputSHA']:raise ValueError('genuine49 scientific receipt lineage')
    logical=b.get('logical_files',{})
    def recorded_file(key,expected):
        ref=logical.get(key)
        if not isinstance(ref,dict) or set(ref)!={'path','sha256'} or ref['sha256']!=expected or files.get(ref['path'])!=expected:raise ValueError('genuine49 no exact original-to-canonical proof mapping')
        return regular(root,ref['path'])
    source=recorded_file(receipt['source_manifest'],out['sourceSHA'])
    recorded_file(receipt['input_manifest'],out['inputSHA'])
    original=Path(b['original_root']);old=json.loads(source.read_text())['files']
    try:canonical={str(Path(k).relative_to(original)):h for k,h in old.items()}
    except ValueError as error:raise ValueError('genuine49 source manifest has an external code locator') from error
    if canonical!=current:raise ValueError('genuine49 actual recorded source graph differs')
    return b,scope,out


def prepare_candidate(root,target,binding,scope,reads=None):
    """Only exact code and named closed outputs; all original JSON bytes remain raw."""
    root=Path(root).resolve();target=Path(target)
    if target.is_symlink():raise ValueError('genuine49 COPY root cannot be symlink')
    target=target.resolve()
    if target==root or target.is_relative_to(root) or root.is_relative_to(target):raise ValueError('genuine49 COPY must be separate from ROOT')
    if target.is_symlink():raise ValueError('genuine49 COPY root cannot be symlink')
    target.mkdir(parents=True,exist_ok=True);copied={}
    for rel,h in {**scope['protected383'],**scope['current_files'],**binding['files']}.items():
        if not approved_file(rel):raise ValueError('genuine49 RAW/non-output file is forbidden')
        src=regular(root,rel);dst=no_links_below(target,rel)
        if reads is not None:reads.append({'path':str(src),'operation':'COPY_SOURCE_SHA_AND_BYTES','role':'code' if rel in scope['current_files'] or rel in scope['protected383'] else 'closed-derived/proof'})
        if not dst.resolve().is_relative_to(target):raise ValueError('genuine49 destination escape')
        same_copy(src,dst,h);copied[str(src)]={'path':str(dst),'sha256':h}
    if 'anchor_view' in binding:
        ref=binding['anchor_view'];anchor_target=no_links_below(target,ANCHOR_REL)
        if not anchor_target.resolve().is_relative_to(target):raise ValueError('genuine49 bounded anchor target escape')
        same_copy(regular(root,ref['path']),anchor_target,ref['sha256'])
    # An explicit new context is not a relabel/rekey of the signed original objects.
    context={'kind':'GENUINE49_EXACT_COPY_CONTEXT_V1','original_root':str(root),'copied_root':str(target),
        'original_binding_sha256':sha(root/BINDING_REL),'copied':copied,'signed_JSON_rewritten':False,'native_generation':False,'bounded_anchor_view':binding.get('anchor_view'),'anchor_logical_target':str(ANCHOR_REL) if 'anchor_view' in binding else None}
    file=target/'COPY_CONTEXT49.json'
    if file.is_symlink():raise ValueError('genuine49 COPY context cannot be a link')
    text=json.dumps(context,sort_keys=True,indent=2)+'\n'
    if file.exists():
        if file.read_text()!=text:raise ValueError('genuine49 COPY context differs')
    else:
        with file.open('x') as out:out.write(text)
    return context


def decode_train_rate(path):
    """Published A TRAIN49 wire. Reconstruct only; no ffill/normalization again."""
    import numpy as np
    import pandas as pd
    d=json.loads(Path(path).read_text())
    if d.get('version')!='TRAIN49_REPORT_RF_SNAPSHOT_V1' or d.get('cutoff')!='2021-12-30' or d.get('series_dtype')!='float64':raise ValueError('genuine49 closed TRAIN RF wire')
    dates=np.asarray(d['dates'],dtype=d['index_dtype']);values=np.asarray(d['values'],np.float64)
    if dates.dtype.kind!='M' or dates.ndim!=1 or values.shape!=dates.shape or not len(dates) or np.isnat(dates).any() or not np.isfinite(values).all():raise ValueError('genuine49 TRAIN RF shape/finite')
    if any(pd.Timestamp(v).tzinfo is not None for v in d['dates']):raise ValueError('genuine49 TRAIN RF timezone')
    index=pd.DatetimeIndex(dates,name=d['index_name'])
    if index.values.dtype.str!=d['index_dtype']:raise ValueError('genuine49 TRAIN RF dtype preservation')
    if index.tz is not None or not index.is_unique or not index.is_monotonic_increasing or not np.array_equal(index.values.astype('datetime64[D]'),index.values) or (index>pd.Timestamp('2021-12-30')).any() or not np.all(np.diff(index.values)==np.timedelta64(1,'D')):raise ValueError('genuine49 TRAIN RF clock')
    return pd.Series(values,index=index,name=d['series_name'],dtype=d['series_dtype'])


def decode_public_rate(path):
    """Exact approved closed report CSV -> unchanged AI.rate_series extraction."""
    import pandas as pd
    import numpy as np
    if sha(path)!=PUBLIC_RF_SHA:raise ValueError('genuine49 historical PUBLIC RF changed')
    d=pd.read_csv(path,float_precision='round_trip',parse_dates=['date'])
    index=pd.DatetimeIndex(d['date']);values=d['stavka_annual'].values
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing or not np.isfinite(values).all():raise ValueError('genuine49 PUBLIC RF schema')
    return pd.Series(values,index=index,name='key_rate')
def decode_factual_rate(path):
    """Derived once with old kr_series arithmetic; decoder performs no fill."""
    import numpy as np
    import pandas as pd
    d=json.loads(Path(path).read_text())
    if d.get('version')!='GENUINE49_CLOSED_FACTUAL_RF_V1' or d.get('observed_strict_upper')!='2026-01-01' or d.get('generated_calendar_end')!='2026-02-27' or pd.Timestamp(d['last_observed'])>=pd.Timestamp('2026-01-01'):raise ValueError('genuine49 factual RF role')
    if d.get('series_dtype')!='float64' or any(pd.Timestamp(v).tzinfo is not None for v in d['dates']):raise ValueError('genuine49 factual RF dtype/timezone')
    a=np.asarray(d['dates'],dtype=d['index_dtype']);v=np.asarray(d['values'],np.float64)
    if a.ndim!=1 or v.shape!=a.shape or not len(a) or np.isnat(a).any() or not np.isfinite(v).all() or not np.all(np.diff(a)==np.timedelta64(1,'D')) or a[-1]!=np.datetime64('2026-02-27'):raise ValueError('genuine49 factual RF clock/values')
    return pd.Series(v,index=pd.DatetimeIndex(a,name=d['index_name']),name=d['series_name'],dtype=d['series_dtype'])
@contextlib.contextmanager
def candidate_modules(root,candidate,binding,scope,reads,*,import_names=None):
    """Separate derived-only IO context; never invokes the synthetic api fixture."""
    import pandas as pd
    import numpy as np
    import warnings
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    root=Path(root).resolve();candidate=Path(candidate).resolve()
    if import_names is None and ('macro_rf' in binding or 't003_registry' in binding):check_t003_registry(root,binding)
    allowed={regular(root,r).resolve() for r in binding['files']}
    code={regular(root,r).resolve() for r in (*scope['protected383'],*scope['current_files'])}
    copied={candidate/p.relative_to(root) for p in allowed|code}
    copied|={candidate/'COPY_CONTEXT49.json'}
    if 'anchor_view' in binding:copied.add(candidate/ANCHOR_REL)
    import sysconfig,site
    libraries={Path(sysconfig.get_path(k)).resolve() for k in ('stdlib','purelib','platlib')}|{Path(site.getusersitepackages()).resolve()}
    library_suffixes={'.py','.pyc','.so','.dylib'}
    if candidate==root or candidate.is_relative_to(root) or root.is_relative_to(candidate):raise ValueError('separate COPY required')
    import numba
    generation=Path(tempfile.mkdtemp(prefix='.genuine49_generated_',dir=candidate)).resolve()
    cache=generation/'numba';scratch=generation/'scratch';cache.mkdir();scratch.mkdir()
    old_env={n:os.environ.get(n) for n in ('NUMBA_CACHE_DIR','TMPDIR')};old_cache=numba.config.CACHE_DIR;old_temp=tempfile.tempdir
    os.environ['NUMBA_CACHE_DIR']=str(cache);os.environ['TMPDIR']=str(scratch);numba.config.CACHE_DIR=str(cache);tempfile.tempdir=str(scratch)
    created=set();directories={generation,cache,scratch};fds={};handles={};memory={};aliases=[]
    string_type=io.StringIO;csv_text={};csv_buffers={}
    readonly_dirs={d for p in allowed|code|copied for d in p.parents if d.is_relative_to(root) or d.is_relative_to(candidate)}
    active={'yes':True};restores=[]
    rng=np.random.get_state();warning_filters=list(warnings.filters);objc=os.environ.get('OBJC_DISABLE_INITIALIZE_FORK_SAFETY')
    def fdstamp(fd):
        try:s=os.fstat(fd);return (s.st_dev,s.st_ino)
        except (OSError,ValueError) as error:raise PermissionError('closed/unobserved descriptor') from error
    def descriptor_path(fd):
        if fd not in fds or fds[fd][1]!=fdstamp(fd):raise PermissionError('unknown/stale input descriptor')
        return fds[fd][0]
    def pathof(v,dir_fd=None):
        if isinstance(v,int):return descriptor_path(v)
        if v is None:return None
        if not isinstance(v,(str,bytes,os.PathLike)):
            if id(v) in memory and memory[id(v)] is v:return None
            base=v.file if isinstance(v,tempfile._TemporaryFileWrapper) else v
            if id(base) in handles:
                owner,p,stamp=handles[id(base)]
                if owner is not base or fdstamp(base.fileno())!=stamp:raise PermissionError('stale input object')
                return p
            if not isinstance(base,io.IOBase):raise PermissionError('unknown input object/buffer')
            name=getattr(base,'name',None)
            if isinstance(name,int):return descriptor_path(base.fileno())
            if not isinstance(name,(str,bytes,os.PathLike)):raise PermissionError('unobserved buffer/descriptor')
            p=Path(os.fsdecode(name)).resolve();s=p.stat()
            if (s.st_dev,s.st_ino)!=fdstamp(base.fileno()):raise PermissionError('input handle identity differs')
            return p
        raw=os.fsdecode(v)
        if aliases and raw in aliases[-1]:return aliases[-1][raw]
        p=Path(raw)
        if not p.is_absolute() and dir_fd is not None:p=descriptor_path(dir_fd)/p
        return p.resolve()
    def no_links(v):
        if not isinstance(v,(str,bytes,os.PathLike)):return
        parts=(Path(os.fsdecode(v)),*Path(os.fsdecode(v)).parents)
        stop=next((i for i,p in enumerate(parts) if p.resolve() in (root,candidate)),None)
        if any(p.is_symlink() for p in (parts[:stop+1] if stop is not None else parts[:1])):raise PermissionError('generated/input symlink denied')
    def read(v):
        if not active['yes']:return
        if id(v) in csv_buffers and v.getvalue()!=csv_buffers[id(v)][1]:raise PermissionError('derived CSV buffer changed after construction')
        base=v.file if isinstance(v,tempfile._TemporaryFileWrapper) else v
        if isinstance(v,int) or id(base) in handles or isinstance(base,io.IOBase) and isinstance(getattr(base,'name',None),int) and base.name in fds:
            p=pathof(v);reads.append({'path':str(p),'operation':'read','role':'observed-descriptor-object'});return
        if id(v) in memory and memory[id(v)] is v:
            reads.append({'path':'memory:'+str(id(v)),'operation':'read','role':'observed-writer-object'});return
        p=pathof(v)
        if p is None:raise PermissionError('unknown input object')
        no_links(v)
        if p in directories or p in readonly_dirs:role='owned-or-declared-directory'
        elif p.is_relative_to(cache) and p.suffix=='.nbi' and not p.exists():
            reads.append({'path':str(p),'operation':'CACHE_MISS','role':'fresh-absent-numba-index'});return
        elif p in allowed:role='ROOT-closed-derived'
        elif p in code:role='authenticated-source'
        elif p in copied:role='candidate-exact-copy'
        elif p in created:role='current-context-generated'
        elif p.suffix.lower() in library_suffixes and any(p.is_relative_to(base) for base in libraries):role='interpreter-library-code'
        else:
            reads.append({'path':str(p),'operation':'DENIED_READ','role':'unlisted-input'})
            raise PermissionError('genuine49 unlisted input denied before IO: '+str(p))
        reads.append({'path':str(p),'operation':'read','role':role})
    def output(v):
        if not active['yes']:return None
        if isinstance(v,(io.BytesIO,string_type)):return None
        p=pathof(v)
        if p is None:return None
        no_links(v)
        if p.is_relative_to(root):raise PermissionError('genuine49 ROOT write denied')
        reports={candidate/'docs/plany/trend'/n for n in ('CEL_SVOD.md','CEL_ITOG3.md','CEL_CELI17.md','CEL_KRUG48.md')}
        if not (p.is_relative_to(candidate/CEL_REL) or p.is_relative_to(generation) or p in reports):raise PermissionError('unowned generated output')
        if p.exists() and p not in created and p not in copied and p not in directories:raise PermissionError('preexisting untracked output')
        if p.is_dir() and any(q.is_symlink() or q.is_file() and q not in created and q not in copied for q in p.rglob('*')):raise PermissionError('untracked child in C output directory')
        return p
    def registered(v):
        if isinstance(v,(io.BytesIO,string_type)):
            memory[id(v)]=v;return
        p=pathof(v)
        if p is None:return
        if p.is_dir():
            directories.add(p)
            for q in p.rglob('*'):
                if q.is_symlink():raise PermissionError('native output symlink')
                if q.is_dir():directories.add(q)
                else:created.add(q);reads.append({'path':str(q),'operation':'write','role':'observed-native-C-output'})
        else:created.add(p);reads.append({'path':str(p),'operation':'write','role':'observed-generated-output'})
    def write(v):output(v)  # preflight only; never mints a capability
    def audit(event,args):
        if not active['yes']:return
        if event=='open':
            mode=args[1];flags=args[2] if len(args)>2 else 0
            writing=isinstance(mode,str) and any(c in mode for c in 'wax+') or isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
            (write if writing else read)(args[0])
        elif event=='os.mkdir':
            p=pathof(args[0]);no_links(args[0])
            if not p.is_relative_to(candidate):raise PermissionError('unowned generated directory')
            if p.exists() and not p.is_dir():raise PermissionError('mkdir cannot authorize existing input')
        elif event in ('os.rename','os.remove','os.rmdir'):
            p=pathof(args[0]);no_links(args[0])
            if p not in created and p not in directories:raise PermissionError('mutation of unobserved artifact')
            if event=='os.rename':output(args[1])
        elif event in ('os.symlink','os.link'):raise PermissionError('generated links forbidden')
    sys.addaudithook(audit)
    def patch(obj,name,fn):restores.append((obj,name,getattr(obj,name)));setattr(obj,name,fn)
    def aliased(fn,values,call):
        aliases.append({os.fsdecode(v):pathof(v,fd) for v,fd in values if isinstance(v,(str,bytes,os.PathLike))})
        try:return call(fn)
        finally:aliases.pop()
    for name in ('rename','replace'):
        old=getattr(os,name)
        def move(src,dst,*a,_old=old,**kw):
            def run(fn):
                source=pathof(src);target=output(dst)
                if source not in created:raise PermissionError('rename source not generated here')
                result=fn(src,dst,*a,**kw);created.discard(source);registered(target)
                reads.append({'path':str(target),'source':str(source),'operation':'rename','role':'tracked-temp-to-final'});return result
            return aliased(_old,[(src,kw.get('src_dir_fd')),(dst,kw.get('dst_dir_fd'))],run)
        patch(os,name,move)
    for name in ('remove','unlink','rmdir'):
        old=getattr(os,name)
        def remove(path,*a,_old=old,**kw):
            def run(fn):
                p=pathof(path)
                if p not in created and p not in directories:raise PermissionError('remove unobserved artifact')
                try:return fn(path,*a,**kw)
                finally:created.discard(p);directories.discard(p)
            return aliased(_old,[(path,kw.get('dir_fd'))],run)
        patch(os,name,remove)
    old_mkdir=os.mkdir
    def mkdir(path,mode=0o777,*,dir_fd=None):
        def run(fn):
            result=fn(path,mode,dir_fd=dir_fd);p=pathof(path);directories.add(p)
            reads.append({'path':str(p),'operation':'mkdir','role':'directory-only-no-input-grant'});return result
        return aliased(old_mkdir,[(path,dir_fd)],run)
    patch(os,'mkdir',mkdir)
    old_open=os.open;old_close=os.close
    def descriptor(path,flags,*a,**kw):
        def run(fn):
            fd=fn(path,flags,*a,**kw);fds[fd]=(pathof(path),fdstamp(fd))
            if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):registered(path)
            return fd
        return aliased(old_open,[(path,kw.get('dir_fd'))],run)
    def close(fd):
        try:return old_close(fd)
        finally:fds.pop(fd,None)
    patch(os,'open',descriptor);patch(os,'close',close)
    for obj in (builtins,io):
        original=obj.open
        def opened(file,mode='r',*a,_old=original,**kw):
            writing=isinstance(mode,str) and any(c in mode for c in 'wax+')
            (output if writing else read)(file)
            result=_old(file,mode,*a,**kw)
            try:
                p=pathof(file);stamp=fdstamp(result.fileno())
                if isinstance(file,(str,bytes,os.PathLike)):
                    st=p.stat()
                    if (st.st_dev,st.st_ino)!=stamp:raise PermissionError('opened descriptor differs from authorized path')
                if writing and isinstance(file,(str,bytes,os.PathLike)):registered(file)
                fds[result.fileno()]=(p,stamp);handles[id(result)]=(result,p,stamp)
            except BaseException:result.close();raise
            return result
        patch(obj,'open',opened)
    def checked(fn):
        def call(source,*a,**kw):
            for p in source if isinstance(source,(list,tuple)) else [source]:read(p)
            return fn(source,*a,**kw)
        return call
    for obj,names in ((np,('load',)),(pickle,('load',)),(json,('load',)),(pd,('read_parquet','read_csv')),(pq,('read_table','read_pandas','read_schema','read_metadata','ParquetFile','ParquetDataset')),(ds,('dataset',))):
        for n in names:
            if hasattr(obj,n):patch(obj,n,checked(getattr(obj,n)))
    class DerivedStringIO(string_type):
        def __init__(self,initial_value='',*a,**kw):
            super().__init__(initial_value,*a,**kw)
            if active['yes'] and csv_text.get(id(initial_value)) is initial_value:memory[id(self)]=self;csv_buffers[id(self)]=(self,initial_value)
    patch(io,'StringIO',DerivedStringIO)
    old_csv=pd.DataFrame.to_csv
    def csv_write(frame,path_or_buf=None,*a,**kw):
        output(path_or_buf);result=old_csv(frame,path_or_buf,*a,**kw)
        if path_or_buf is None:
            if active['yes'] and result:csv_text[id(result)]=result
        else:registered(path_or_buf)
        return result
    patch(pd.DataFrame,'to_csv',csv_write)
    old_df=pd.DataFrame.to_parquet
    def df_write(frame,path=None,*a,**kw):
        output(path);result=old_df(frame,path,*a,**kw);registered(path);return result
    patch(pd.DataFrame,'to_parquet',df_write)
    for obj,name,key in ((pq,'write_table','where'),(pq,'write_to_dataset','root_path'),(ds,'write_dataset','base_dir')):
        old=getattr(obj,name)
        def native(table,where=None,*a,_old=old,_key=key,**kw):
            destination=where if where is not None else kw.get(_key);output(destination)
            result=_old(table,where,*a,**kw) if where is not None else _old(table,*a,**kw)
            registered(destination);return result
        patch(obj,name,native)
    old_writer=pq.ParquetWriter
    def writer(where,*a,**kw):
        output(where);result=old_writer(where,*a,**kw);registered(where);return result
    patch(pq,'ParquetWriter',writer)
    names={Path(p).stem for p in [*scope['protected383'],*scope['current_files']]}|{'trend_gate_fixture3839'}
    names|=LATE_CODE
    previous={n:m for n,m in sys.modules.items() if n in names};paths=list(sys.path);finders=list(sys.meta_path)
    for n in previous:sys.modules.pop(n)
    sys.path.insert(0,str(candidate/'scripts/trend'))
    class NamedSource(importlib.abc.MetaPathFinder,importlib.abc.Loader):
        def find_spec(self,fullname,path=None,target=None):
            if fullname not in LATE_CODE:return None
            rel='tests/'+fullname+'.py'
            if rel not in binding['files']:raise PermissionError('genuine49 undeclared named helper CODE')
            source=regular(root,rel)
            return importlib.util.spec_from_file_location(fullname,source,loader=self)
        def create_module(self,spec):return None
        def exec_module(self,module):
            rel='tests/'+module.__name__+'.py';source=regular(root,rel);payload=source.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=binding['files'][rel]:raise ValueError('genuine49 named helper SOURCE changed')
            # Execute only fresh authenticated SRC; no unverified ROOT cache reads.
            before_path=list(sys.path)
            try:exec(compile(payload,str(source),'exec'),module.__dict__)
            finally:sys.path[:]=before_path
    sys.meta_path.insert(0,NamedSource())
    try:
        requested=('cel_grid49','cel_run49','cel_select49','cel_doc49','cel_run','cel_vorota','cel','cel_svod','cel_itog','cel_itog2','cel_itog3','cel_div','cel_run9','chest_lib','cel_dannye') if import_names is None else import_names
        modules={n:importlib.import_module(n) for n in requested}
        def denied_raw(*a,**kw):raise PermissionError('genuine49 raw/global price/rate/DIV loader forbidden; explicit closed provider required')
        if import_names is None:
            for name in ('read_bars','read_imoex','read_rate_vladelec','load_market','read_rate'):
                if hasattr(modules['cel_dannye'],name):setattr(modules['cel_dannye'],name,denied_raw)
            for mod,names_ in (('cel_dannye3',('load_market3',)),('a_itog_lib',('implied_rate',)),('sharpe_pech_lib',('kr_series',)),('cel_div',('read_svod',))):
                loaded=importlib.import_module(mod)
                for name in names_:
                    if hasattr(loaded,name):setattr(loaded,name,denied_raw)
        if import_names is None and ('macro_rf' in binding or 'macro_provenance' in binding):
            rel='tests/trend49/global_rates49.py';payload=regular(root,rel).read_bytes()
            if hashlib.sha256(payload).hexdigest()!=binding['files'].get(rel):raise ValueError('closed global rate provider source drift')
            provider={'__file__':str(candidate/rel),'__name__':'closed_global_rates49'}
            exec(compile(payload,str(candidate/rel),'exec'),provider)
            provider['install'](root,candidate,binding,modules,reads)
        yield modules
    finally:
        for n in list(sys.modules):
            if n in names:sys.modules.pop(n)
        sys.modules.update(previous);sys.path[:]=paths;sys.meta_path[:]=finders;active['yes']=False
        for obj,name,old in reversed(restores):setattr(obj,name,old)
        numba.config.CACHE_DIR=old_cache;tempfile.tempdir=old_temp
        for key,value in old_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        np.random.set_state(rng);warnings.filters[:]=warning_filters
        if objc is None:os.environ.pop('OBJC_DISABLE_INITIALIZE_FORK_SAFETY',None)
        else:os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY']=objc
