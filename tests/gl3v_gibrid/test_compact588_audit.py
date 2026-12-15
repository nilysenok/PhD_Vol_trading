"""Independent decoder acceptance: only fresh synthetic files in the own copy."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import struct
import tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO=Path(__file__).absolute().parents[2]
spec=importlib.util.spec_from_file_location('audit_compact588',REPO/'docs/plany/gibrid/proverka/compact588.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


def reference_hash(frame):
 # Independent byte assembly, including lengths in bytes, no index bytes.
 parts=[struct.pack('<QQ',len(frame),len(frame.columns))]
 for name in frame:
  s=frame[name]
  for value in (name,str(s.dtype)):
   data=value.encode('utf8');parts.extend([struct.pack('<Q',len(data)),data])
  parts.append(bytes(s.isna().astype('uint8')))
  if s.dtype==object:
   for value in s:
    data=value.encode('utf8');parts.extend([struct.pack('<Q',len(data)),data])
  elif str(s.dtype)=='datetime64[ns]':parts.append(np.asarray(s).view('<i8').tobytes())
  else:parts.append(np.asarray(s,dtype={'float64':'<f8','int64':'<i8','bool':'?'}[str(s.dtype)]).tobytes())
 return hashlib.sha256(b''.join(parts)).hexdigest()


def save(frame,path):
 # Arrow valid-NaN arrays preserve payloads; do not normalize through pandas nulls.
 arrays=[pa.array(frame[col].to_numpy(),from_pandas=False) for col in frame]
 table=pa.Table.from_arrays(arrays,names=list(frame.columns))
 path.parent.mkdir(parents=True,exist_ok=True)
 pq.write_table(table,path,use_dictionary=False,compression='zstd')
 return hashlib.sha256(path.read_bytes()).hexdigest()


def originals(period='full',h=1,n=589):
 days={'full':['2017-01-04','2017-01-03','2017-01-03'],'T2019':['2019-01-04','2019-01-03','2019-01-03'],'extended':['2026-02-02','2017-01-03','2025-01-03']}[period]
 date=pd.to_datetime(days);anchor=pd.DataFrame(dict(ticker=['Б','A','Б'],date=date,tp=date+pd.Timedelta(days=1),rv=[.2,.3,.4],state=np.array([1,0,2],dtype='int64'),H152_P22=[.2,.3,.4],f_harj=[.3,.4,.5],note=['','ёж','x']))
 nan=np.array([0x3ff0000000000000,0x8000000000000000,0x7ff8000000000032],dtype='uint64').view('float64')
 full={}
 for key in c.KEYS:
  f=anchor.copy();f['B']=[.2,.3,.4]
  f['x1']=np.array([.1,0.,.3]);f['x2']=nan.copy();f['x3']=[.4,.5,.6]
  if key=='P63':
   f['x1']=np.array([.1,-0.,.3]);f['x2']=np.array([1.,-0.,np.nan]);f['x3']=[.4,.5,.7]
  f['b1']=[.5,.5,.5];f['b2']=[0.,0.,0.];f['b3']=[.5,.5,.5]
  f[f'H{n}_{key}']=[.25,.35,.45];f['valid']=np.array([True,False,True]);f['tag']=['','','done']
  if key=='P5':f=f[list(reversed(f.columns))]
  full[key]=f
 return anchor,full


def write_group(root,period='full',h=1,n=589,version=3,original=None):
 anchor,full=originals(period,h,n) if original is None else original
 anchor_sha=save(anchor,root/'krug_152'/f'H152_P22_{period}_h{h}.parquet')
 group=root/f'krug_{n}';group.mkdir(parents=True,exist_ok=True)
 manifest=dict(version=version,round=n,period=period,h=h,rows=len(anchor),anchor_sha256=anchor_sha,files={})
 inherited=[col for col in anchor if col not in c.KEEP]
 for key in c.KEYS:
  frame=full[key];shared=[]
  if key!='P22' and not (version==2 and period=='T2019' and h==22):
   for col in c.X:
    if str(frame[col].dtype)==str(full['P22'][col].dtype) and frame[col].to_numpy().tobytes()==full['P22'][col].to_numpy().tobytes():shared.append(col)
  physical=frame[[col for col in frame if col not in inherited+shared]]
  sha=save(physical,group/f'H{n}_{key}_{period}_h{h}.parquet')
  manifest['files'][key]=dict(columns=list(frame.columns),inherited=inherited.copy(),shared_x=shared,parquet_sha256=sha,logical_sha256=reference_hash(frame))
 path=group/f'H{n}_group_{period}_h{h}.json';path.write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf8')
 return manifest,full,path


@pytest.fixture
def root(monkeypatch):
 c.CANON.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.audit_compact588_',dir=c.CANON) as tmp:
  root=Path(tmp)/'synthetic588_a';root.mkdir()
  monkeypatch.setattr(c,'DATA',root);monkeypatch.setattr(c,'DOCS',root/'docs')
  yield root


def path(root,key='P5',period='full',h=1,n=589):return root/f'krug_{n}'/f'H{n}_{key}_{period}_h{h}.parquet'
def reseal(manifest,file):file.write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf8')


def test_hash_hand_encoded_utf8_null_bits_and_order():
 frame=pd.DataFrame({'я':['','ё'],'n':np.array([0.,-0.])})
 assert c.logical_sha256(frame)==reference_hash(frame)
 assert c.logical_sha256(frame)!=c.logical_sha256(frame[['n','я']])
 a=pd.Series(np.array([0x7ff8000000000032],dtype='uint64').view('float64'))
 b=pd.Series(np.array([np.nan]));assert not c.bitwise_equal(a,b)
 assert not c.bitwise_equal(pd.Series([0.]),pd.Series([-0.]))

@pytest.mark.parametrize('period,h',[('full',1),('T2019',22),('extended',5)])
def test_roundtrip_full_and_projections(root,period,h):
 manifest,full,j=write_group(root,period,h)
 for key in c.KEYS:
  actual=c.read(path(root,key,period,h),manifest_sha256=hashlib.sha256(j.read_bytes()).hexdigest())
  assert c.logical_sha256(actual)==reference_hash(full[key])
  pd.testing.assert_frame_equal(actual,full[key],check_exact=True)
  cols=['ticker',f'H589_{key}','x2'];pd.testing.assert_frame_equal(c.read(path(root,key,period,h),columns=cols),full[key][cols],check_exact=True)
 assert manifest['files']['P5']['shared_x']==list(c.X) and not manifest['files']['P63']['shared_x']
 assert c.read(path(root,'P22',period,h)).x2.to_numpy().view('uint64')[2]==0x7ff8000000000032


def test_original_v2_explicit_only(root):
 manifest,full,j=write_group(root,'T2019',22,n=588,version=2)
 assert not manifest['files']['P5']['shared_x']
 pd.testing.assert_frame_equal(c.read(path(root,period='T2019',h=22,n=588),version=2),full['P5'])
 with pytest.raises(c.ArchiveError):c.read(path(root,period='T2019',h=22,n=588))


def test_all_three_required_for_a_projection(root):
 write_group(root);path(root,'P63').unlink()
 with pytest.raises((c.ArchiveError,OSError)):c.read(path(root,'P22'),columns=['date'])

@pytest.mark.parametrize('part',['data','anchor','manifest_pin'])
def test_sha_corruption(root,part):
 manifest,full,j=write_group(root)
 if part=='manifest_pin':
  with pytest.raises(c.ArchiveError):c.read(path(root),manifest_sha256='0'*64)
 else:
  q=path(root,'P63') if part=='data' else root/'krug_152/H152_P22_full_h1.parquet'
  with q.open('ab') as stream:stream.write(b'changed')
  with pytest.raises(c.ArchiveError):c.read(path(root))


def test_duplicate_json_and_extra_fields(root):
 manifest,full,j=write_group(root);raw=j.read_text();j.write_text('{"version":3,'+raw[1:])
 with pytest.raises(c.ArchiveError):c.read(path(root))
 reseal(dict(manifest,unexpected=True),j)
 with pytest.raises(c.ArchiveError):c.read(path(root))

@pytest.mark.parametrize('field,value',[('version',True),('round',True),('rows',0),('period','extended'),('h',5)])
def test_bad_manifest_identity(root,field,value):
 manifest,full,j=write_group(root);manifest[field]=value;reseal(manifest,j)
 with pytest.raises(c.ArchiveError):c.read(path(root))


def test_alias_mandatory_and_not_tolerance(root):
 manifest,full,j=write_group(root)
 # Keep physically equal x but fail to declare mandatory aliases.
 entry=manifest['files']['P5'];entry['shared_x']=[]
 physical=full['P5'][[col for col in full['P5'] if col not in entry['inherited']]]
 entry['parquet_sha256']=save(physical,path(root));reseal(manifest,j)
 with pytest.raises(c.ArchiveError):c.read(path(root))
 # A one-bit change must remain physical; no approximate equality.
 a=full['P63'].x3.to_numpy(copy=True);a[2]=np.nextafter(full['P22'].x3.iloc[2],np.inf)
 full['P63']['x3']=a


def test_logical_sha_and_column_projection(root):
 manifest,full,j=write_group(root);manifest['files']['P5']['logical_sha256']='0'*64;reseal(manifest,j)
 with pytest.raises(c.ArchiveError):c.read(path(root),columns=['ticker'])


def test_out_of_bounds_filtered_before_pandas(root):
 anchor,full=originals();anchor.loc[0,'date']=pd.Timestamp('2026-03-02');anchor.loc[0,'tp']=pd.Timestamp('2026-03-03')
 for f in full.values():f.loc[0,['date','tp']]=anchor.loc[0,['date','tp']]
 write_group(root,original=(anchor,full))
 with pytest.raises(c.ArchiveError,match='Forbidden date/tp'):c.read(path(root))


def test_duplicate_keys_and_invalid_forecast(root):
 anchor,full=originals();anchor.loc[0,['ticker','date','tp']]=anchor.loc[2,['ticker','date','tp']]
 for f in full.values():
  for col in ('ticker','date','tp'):f.loc[0,col]=anchor.loc[0,col]
 write_group(root,original=(anchor,full))
 with pytest.raises(c.ArchiveError,match='Duplicate row'):c.read(path(root))


def test_forecast_validation(root):
 anchor,full=originals();full['P5']['H589_P5']=np.array([.2,0.,.3])
 write_group(root,original=(anchor,full))
 with pytest.raises(c.ArchiveError,match='forecast'):c.read(path(root))


def test_changed_reference_field_even_resealed(root):
 anchor,full=originals();full['P5']['rv']=[.9,.3,.4]
 write_group(root,original=(anchor,full))
 with pytest.raises(c.ArchiveError,match='Changed anchor'):c.read(path(root))

@pytest.mark.parametrize('level',['file','folder','root','hardlink'])
def test_no_links_any_level(root,monkeypatch,level):
 write_group(root)
 if level=='file':
  q=path(root);target=q.with_suffix('.backup');q.rename(target);q.symlink_to(target)
 elif level=='folder':
  q=root/'krug_589';target=root/'target';q.rename(target);q.symlink_to(target,target_is_directory=True)
 elif level=='root':
  alias=root.parent/'link';alias.symlink_to(root,target_is_directory=True);monkeypatch.setattr(c,'DATA',alias);root=alias
 else:os.link(path(root),root/'hardlink')
 with pytest.raises((OSError,c.ArchiveError)):c.read(path(root))


def test_canonical_paths(root):
 write_group(root)
 for q in [root.parent/'foreigncopy/krug_589/H589_P5_full_h1.parquet',root/'krug_589/H0589_P5_full_h1.parquet',root/'krug_589/H589_P5_full_h5.parquet/../H589_P5_full_h1.parquet']:
  with pytest.raises((OSError,c.ArchiveError)):c.read(q)


def test_registry(root):
 groups={}
 for period in ('full','T2019','extended'):
  for h in (1,5,22):
   manifest,full,j=write_group(root,period,h);groups[f'{period}_h{h}']=hashlib.sha256(j.read_bytes()).hexdigest()
 folder=c.DOCS/'krug_589';folder.mkdir(parents=True)
 registry=folder/'STORAGE588.json';registry.write_text(json.dumps(dict(version=3,round=589,groups=groups)))
 pd.testing.assert_frame_equal(c.read_registered(path(root)),originals()[1]['P5'])
 groups['extended_h22']=groups['full_h1'];registry.write_text(json.dumps(dict(version=3,round=589,groups=groups)))
 with pytest.raises(c.ArchiveError):c.read_registered(path(root))


def test_one_bit_inequality_remains_physical(root):
 anchor,full=originals();values=full['P63'].x3.to_numpy(copy=True)
 values[2]=np.nextafter(full['P22'].x3.iloc[2],np.inf);full['P63']['x3']=values
 manifest,full,j=write_group(root,original=(anchor,full))
 assert 'x3' not in manifest['files']['P63']['shared_x']
 pd.testing.assert_frame_equal(c.read(path(root,'P63')),full['P63'],check_exact=True)
 assert c.read(path(root,'P63')).x3.iloc[2]!=full['P22'].x3.iloc[2]


def test_bounds_expression_in_every_arrow_read(root,monkeypatch):
 write_group(root);calls=[];original=c.pq.read_table
 def bounded(*args,**kwargs):
  assert kwargs.get('filters') is not None
  text=str(kwargs['filters']);assert 'date' in text and 'tp' in text
  calls.append(text);return original(*args,**kwargs)
 monkeypatch.setattr(c.pq,'read_table',bounded)
 c.read(path(root),columns=['date'])
 assert len(calls)==4


def test_physical_row_rejection_before_pandas(root,monkeypatch):
 anchor,full=originals();anchor.loc[0,'date']=pd.Timestamp('2026-03-02');anchor.loc[0,'tp']=pd.Timestamp('2026-03-03')
 for f in full.values():
  f.loc[0,'date']=anchor.loc[0,'date'];f.loc[0,'tp']=anchor.loc[0,'tp']
 write_group(root,original=(anchor,full));original=c.pq.read_table
 class NoPandas:
  def __init__(self,n):self.num_rows=n
  def to_pandas(self):raise AssertionError('Forbidden pandas materialization')
 def bounded(*args,**kwargs):return NoPandas(original(*args,**kwargs).num_rows)
 monkeypatch.setattr(c.pq,'read_table',bounded)
 with pytest.raises(c.ArchiveError,match='Forbidden date/tp'):c.read(path(root))


@pytest.mark.parametrize('badtype',['int32','object_null','index','extra'])
def test_physical_schema_and_index_guards(root,badtype):
 manifest,full,j=write_group(root);entry=manifest['files']['P5'];q=path(root)
 physical=full['P5'][[col for col in full['P5'] if col not in entry['inherited']+entry['shared_x']]].copy()
 if badtype=='int32':physical['valid']=physical.valid.astype('int32')
 elif badtype=='object_null':physical.loc[0,'tag']=None
 elif badtype=='extra':physical['unexpected']=1.
 else:physical.index=pd.RangeIndex(1,4)
 # Preserve pandas metadata intentionally for the index rejection case.
 physical.to_parquet(q,index=None)
 entry['parquet_sha256']=hashlib.sha256(q.read_bytes()).hexdigest();reseal(manifest,j)
 with pytest.raises(c.ArchiveError):c.read(path(root))


def test_forbid_current_forecast_and_anchor_x(root):
 anchor,full=originals();full['P5']['H589_P63']=1.
 write_group(root,original=(anchor,full))
 with pytest.raises(c.ArchiveError,match='Additional'):c.read(path(root))


def test_unknown_column_old_round_and_null_object_hash(root):
 write_group(root)
 with pytest.raises(c.ArchiveError):c.read(path(root),columns=['missing'])
 with pytest.raises(c.ArchiveError):c.read(root/'krug_587/H587_P22_full_h1.parquet')
 with pytest.raises(c.ArchiveError):c.logical_sha256(pd.DataFrame({'s':[None]}))


def load_benchmark_module():
 path=REPO/'docs/plany/gibrid/proverka/krug36_38_bench_audit.py'
 spec=importlib.util.spec_from_file_location('synthetic_benchmark_compact588',path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def register_all(root):
 groups={}
 for period in ('full','T2019','extended'):
  for h in (1,5,22):
   manifest,full,j=write_group(root,period,h);groups[f'{period}_h{h}']=hashlib.sha256(j.read_bytes()).hexdigest()
 folder=c.DOCS/'krug_589';folder.mkdir(parents=True,exist_ok=True)
 (folder/'STORAGE588.json').write_text(json.dumps(dict(version=3,round=589,groups=groups)))


def test_benchmark_new_route_registered_canonical_no_glob(root,monkeypatch):
 register_all(root);bench=load_benchmark_module()
 monkeypatch.setattr(bench.compact588,'DATA',root);monkeypatch.setattr(bench.compact588,'DOCS',c.DOCS)
 def no_glob(*args,**kwargs):raise AssertionError('New route must not glob')
 monkeypatch.setattr(Path,'glob',no_glob)
 panels=list(bench.forecast_panels(589,1,root/'ignored'))
 assert [name for p,f,name in panels]==['H589_P22','H589_P5','H589_P63']
 for p,f,name in panels:
  assert p==root/'krug_589'/f'{name}_full_h1.parquet'
  assert list(f)==['ticker','date','tp','rv',name]
  pd.testing.assert_frame_equal(f,originals()[1][name.split('_')[1]][list(f)],check_exact=True)


def test_benchmark_legacy_route_unchanged_no_registry(root,monkeypatch):
 bench=load_benchmark_module();folder=root/'krug_587';folder.mkdir()
 original=originals(n=587)[1]['P5'];save(original,folder/'H587_P5_full_h1.parquet')
 def no_new(*args,**kwargs):raise AssertionError('Legacy route must not use new decoder')
 monkeypatch.setattr(bench.compact588,'read_registered',no_new)
 panel=list(bench.forecast_panels(587,1,folder))
 assert len(panel)==1 and panel[0][2]=='H587_P5'
 pd.testing.assert_frame_equal(panel[0][1],original,check_exact=True)


def test_benchmark_import_and_dispatch_never_read_project_rows(root,monkeypatch):
 register_all(root)
 original=pd.read_parquet
 def synthetic_only(file,*args,**kwargs):
  require=Path(file).absolute().is_relative_to(root)
  assert require,'Attempt to read project rows outside synthetic fixture'
  return original(file,*args,**kwargs)
 def no_csv(*args,**kwargs):raise AssertionError('No benchmark/source CSV may be opened')
 monkeypatch.setattr(pd,'read_parquet',synthetic_only);monkeypatch.setattr(pd,'read_csv',no_csv)
 bench=load_benchmark_module();monkeypatch.setattr(bench.compact588,'DATA',root);monkeypatch.setattr(bench.compact588,'DOCS',c.DOCS)
 assert len(list(bench.forecast_panels(589,1,root/'ignored')))==3
