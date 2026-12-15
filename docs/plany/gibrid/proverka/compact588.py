"""Independent compact588 decoder. Written from the message specification only.
Version 3 is operational; explicit v2 is limited to the original synthetic588_a.
Importing this module never reads an archive.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import stat
import struct
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

REPO=Path(__file__).absolute().parents[4]
CANON=REPO/'data/regen/gl3v_gibrid'
DATA=CANON
KEEP=('ticker','date','tp','rv','state','H152_P22','f_harj','B')
KEYS=('P22','P5','P63')
X=('x1','x2','x3')
TOP={'version','round','period','h','rows','anchor_sha256','files'}
ENTRY={'columns','inherited','shared_x','parquet_sha256','logical_sha256'}
HEX=re.compile(r'[0-9a-f]{64}\Z')
PATTERN=re.compile(r'H([1-9][0-9]*)_(P22|P5|P63)_(full|T2019|extended)_h(1|5|22)\.parquet\Z')

class ArchiveError(ValueError):pass

def require(condition,message):
 if not condition:raise ArchiveError(message)

def _index(frame):
 require(frame.index.equals(pd.RangeIndex(len(frame))) and frame.index.name is None,'Noncanonical row index')

def _schema(frame):
 require(isinstance(frame,pd.DataFrame),'Expected DataFrame')
 _index(frame)
 require(len(frame)>0,'Empty archive')
 require(all(type(c) is str for c in frame.columns) and frame.columns.is_unique,'Invalid columns')
 for name in frame:
  s=frame[name];dtype=str(s.dtype)
  require(dtype in ('float64','int64','bool','datetime64[ns]','object'),f'Unsupported dtype: {name}')
  if dtype=='object':require(all(type(v) is str for v in s.to_numpy()),f'Object null/non-string: {name}')


def _u64(n):return struct.pack('<Q',int(n))
def _string(value):
 b=value.encode('utf-8');return _u64(len(b))+b

def _column(s):
 dtype=str(s.dtype)
 if dtype=='float64':return s.to_numpy().astype('<f8',copy=False).tobytes(order='C')
 if dtype=='int64':return s.to_numpy().astype('<i8',copy=False).tobytes(order='C')
 if dtype=='bool':return s.to_numpy(dtype=np.bool_).tobytes(order='C')
 if dtype=='datetime64[ns]':return s.to_numpy().view('i8').astype('<i8',copy=False).tobytes(order='C')
 if dtype=='object':return b''.join(_string(v) for v in s.to_numpy())
 raise ArchiveError('Unsupported dtype')

def logical_sha256(frame):
 _schema(frame)
 h=hashlib.sha256();h.update(_u64(len(frame)));h.update(_u64(len(frame.columns)))
 for name in frame:
  s=frame[name];h.update(_string(name));h.update(_string(str(s.dtype)))
  h.update(s.isna().to_numpy(dtype=np.uint8).tobytes(order='C'));h.update(_column(s))
 return h.hexdigest()

def bitwise_equal(a,b):
 return str(a.dtype)==str(b.dtype) and len(a)==len(b) and a.isna().to_numpy(dtype=np.uint8).tobytes()==b.isna().to_numpy(dtype=np.uint8).tobytes() and _column(a)==_column(b)

def _components(path):
 p=Path(path)
 require(p.is_absolute() and '..' not in p.parts,'Absolute canonical path required')
 return p

def _safe_bytes(path):
 # Walk from / via directory FDs: no symlink is followed at any level.
 p=_components(path);flags=os.O_RDONLY|os.O_NOFOLLOW|getattr(os,'O_CLOEXEC',0)
 fd=os.open('/',flags|os.O_DIRECTORY)
 try:
  for component in p.parts[1:-1]:
   nxt=os.open(component,flags|os.O_DIRECTORY,dir_fd=fd);os.close(fd);fd=nxt
  filefd=os.open(p.name,flags,dir_fd=fd)
  try:
   before=os.fstat(filefd)
   require(stat.S_ISREG(before.st_mode) and before.st_nlink==1,'Not a regular single-link file')
   chunks=[]
   while True:
    block=os.read(filefd,1024*1024)
    if not block:break
    chunks.append(block)
   after=os.fstat(filefd)
   require((before.st_ino,before.st_dev,before.st_size,before.st_mtime_ns,before.st_ctime_ns,before.st_nlink)==(after.st_ino,after.st_dev,after.st_size,after.st_mtime_ns,after.st_ctime_ns,after.st_nlink),'File changed during read')
   return b''.join(chunks)
  finally:os.close(filefd)
 finally:os.close(fd)

def _pairs(items):
 out={}
 for key,value in items:
  require(key not in out,'Duplicate JSON key');out[key]=value
 return out

def _sha(value):require(type(value) is str and HEX.fullmatch(value) is not None,'Invalid SHA256')

def _list(value):
 require(type(value) is list and all(type(c) is str for c in value) and len(value)==len(set(value)),'Invalid column list')

def _path(path,version):
 root=_components(DATA);require(root==CANON or root.is_relative_to(CANON),'DATA outside own canonical root')
 p=_components(path);require(p.parent.parent==root,'Path outside DATA')
 match=PATTERN.fullmatch(p.name);require(match is not None,'Noncanonical archive name')
 n,key,period,h=match.groups();n=int(n);h=int(h)
 require(n>=588 and p.parent.name==f'krug_{n}','Round/path mismatch')
 require(type(version) is int and version in (2,3),'Unsupported decoder version')
 if version==2:require(n==588 and root.name=='synthetic588_a','Version2 restricted to original synthetic fixture')
 return root,p,n,key,period,h

def _validate_manifest(value,n,period,h,version):
 require(type(value) is dict and set(value)==TOP,'Unexpected manifest fields')
 require(type(value['version']) is int and value['version']==version,'Version mismatch')
 require(type(value['round']) is int and value['round']==n,'Manifest round mismatch')
 require(type(value['h']) is int and value['h']==h and type(value['period']) is str and value['period']==period,'Manifest period/h mismatch')
 require(type(value['rows']) is int and 0<value['rows']<2**64,'Invalid row count')
 _sha(value['anchor_sha256'])
 require(type(value['files']) is dict and set(value['files'])==set(KEYS),'Incomplete group')
 for key,entry in value['files'].items():
  require(type(entry) is dict and set(entry)==ENTRY,'Unexpected file entry')
  for field in ('columns','inherited','shared_x'):_list(entry[field])
  for field in ('parquet_sha256','logical_sha256'):_sha(entry[field])
  require(entry['shared_x']==[c for c in X if c in entry['shared_x']],'Invalid shared_x order/names')
  if key=='P22' or (version==2 and period=='T2019' and h==22):require(not entry['shared_x'],'Forbidden shared x')


def _filters(period):
 low=pd.Timestamp('2019-01-01' if period=='T2019' else '2017-01-01')
 upper=pd.Timestamp({'full':'2026-01-01','T2019':'2020-01-01','extended':'2026-02-04'}[period])
 return (ds.field('date')>=low)&(ds.field('date')<upper)&(ds.field('tp')>low)&(ds.field('tp')<=pd.Timestamp('2026-02-03'))&(ds.field('tp')>ds.field('date'))

def _frame(blob,rows,columns,period):
 # Count/schema checked before decoding; bound both temporal columns before pandas.
 pf=pq.ParquetFile(pa.BufferReader(blob))
 require(pf.metadata.num_rows==rows,'Physical row count mismatch')
 require(pf.schema_arrow.names==columns,'Physical schema/projection mismatch')
 require(pf.schema_arrow.field('date').type==pa.timestamp('ns') and pf.schema_arrow.field('tp').type==pa.timestamp('ns'),'Datetime ns required')
 table=pq.read_table(pa.BufferReader(blob),columns=columns,filters=_filters(period))
 require(table.num_rows==rows,'Forbidden date/tp rows excluded by filter')
 result=table.to_pandas();_schema(result)
 require(list(result.columns)==columns,'Changed column order')
 return result

def _keys(frame):
 require({'ticker','date','tp'}.issubset(frame.columns),'Missing key')
 require(str(frame.ticker.dtype)=='object' and all(type(v) is str and len(v)>0 for v in frame.ticker),'Invalid ticker')
 require(str(frame.date.dtype)==str(frame.tp.dtype)=='datetime64[ns]','Invalid date dtype')
 require(not frame.date.isna().any() and not frame.tp.isna().any(),'NaT key')
 require(not frame.duplicated(['ticker','date']).any() and not frame.duplicated(['ticker','tp']).any(),'Duplicate row key')
 require(frame.tp.gt(frame.date).all() and frame.tp.le(pd.Timestamp('2026-02-03')).all(),'Forbidden target date')

def read(path,columns=None,manifest_sha256=None,*,version=3):
 root,p,n,requested,period,h=_path(path,version)
 if columns is not None:
  require(isinstance(columns,(list,tuple)) and all(type(c) is str for c in columns) and len(columns)==len(set(columns)),'Invalid requested columns')
 manifest_path=p.parent/f'H{n}_group_{period}_h{h}.json'
 manifest_bytes=_safe_bytes(manifest_path)
 if manifest_sha256 is not None:
  _sha(manifest_sha256);require(hashlib.sha256(manifest_bytes).hexdigest()==manifest_sha256,'Manifest SHA mismatch')
 try:value=json.loads(manifest_bytes.decode('utf-8'),object_pairs_hook=_pairs)
 except (UnicodeError,json.JSONDecodeError) as e:raise ArchiveError('Invalid JSON') from e
 _validate_manifest(value,n,period,h,version);rows=value['rows']
 anchor_path=root/'krug_152'/f'H152_P22_{period}_h{h}.parquet'
 anchor_bytes=_safe_bytes(anchor_path)
 require(hashlib.sha256(anchor_bytes).hexdigest()==value['anchor_sha256'],'Anchor SHA mismatch')
 anchor_columns=pq.ParquetFile(pa.BufferReader(anchor_bytes)).schema_arrow.names
 require(set(KEEP)-{'B'}<=set(anchor_columns),'Anchor lacks KEEP')
 require(not set(X+('b1','b2','b3','B'))&set(anchor_columns),'Forbidden anchor fields')
 anchor=_frame(anchor_bytes,rows,anchor_columns,period);_keys(anchor)
 inherited=[c for c in anchor if c not in KEEP]
 decoded={}
 for key in KEYS:
  entry=value['files'][key];full=entry['columns'];shared=entry['shared_x']
  require(entry['inherited']==inherited,'Inherited list differs from full reference')
  mandatory=set(anchor_columns)|set(KEEP)|set(X)|{'b1','b2','b3',f'H{n}_{key}'}
  require(mandatory<=set(full),'Missing mandatory logical columns')
  require(not any(c.startswith(f'H{n}_') and c!=f'H{n}_{key}' and not c.endswith('_k') for c in full),'Additional current-round forecast')
  require(set(inherited+shared)<=set(full) and not set(inherited)&set(shared),'Invalid omitted columns')
  physical=[c for c in full if c not in inherited and c not in shared]
  filename=p.parent/f'H{n}_{key}_{period}_h{h}.parquet'
  blob=_safe_bytes(filename);require(hashlib.sha256(blob).hexdigest()==entry['parquet_sha256'],'Parquet SHA mismatch')
  frame=_frame(blob,rows,physical,period);_keys(frame)
  for col in inherited:frame[col]=anchor[col].copy()
  for col in shared:frame[col]=decoded['P22'][col].copy()
  frame=frame.loc[:,full];_schema(frame)
  for col in anchor:require(bitwise_equal(frame[col],anchor[col]),f'Changed anchor field: {col}')
  forecast=frame[f'H{n}_{key}']
  require(str(forecast.dtype)=='float64' and np.isfinite(forecast).all() and forecast.gt(0).all(),'Invalid own forecast')
  for col in X+('b1','b2','b3','B'):
   require(str(frame[col].dtype) in ('float64','int64','bool'),f'Non-numeric own field: {col}')
  if key!='P22':
   eligible=[c for c in X if bitwise_equal(frame[c],decoded['P22'][c])]
   if version==2 and period=='T2019' and h==22:eligible=[]
   require(shared==eligible,'Alias policy mismatch')
  require(logical_sha256(frame)==entry['logical_sha256'],'Logical SHA mismatch')
  decoded[key]=frame
 result=decoded[requested]
 if columns is not None:
  require(set(columns)<=set(result.columns),'Unknown requested column');result=result.loc[:,list(columns)]
 return result

DOCS=REPO/'docs/plany/gibrid'
REGISTRY_GROUPS=tuple(f'{period}_h{h}' for period in ('full','T2019','extended') for h in (1,5,22))

def read_registered(path,columns=None):
 _,p,n,key,period,h=_path(path,3)
 docs=_components(DOCS);require(docs.is_relative_to(REPO),'Registry outside own copy')
 blob=_safe_bytes(docs/f'krug_{n}'/'STORAGE588.json')
 try:value=json.loads(blob.decode('utf-8'),object_pairs_hook=_pairs)
 except (UnicodeError,json.JSONDecodeError) as e:raise ArchiveError('Invalid registry JSON') from e
 require(type(value) is dict and set(value)=={'version','round','groups'},'Unexpected registry fields')
 require(type(value['version']) is int and value['version']==3 and type(value['round']) is int and value['round']==n,'Invalid registry identity')
 groups=value['groups'];require(type(groups) is dict and set(groups)==set(REGISTRY_GROUPS),'Incomplete registry')
 for sha in groups.values():_sha(sha)
 require(len(set(groups.values()))==9,'Duplicate registered SHA/path')
 return read(p,columns=columns,manifest_sha256=groups[f'{period}_h{h}'],version=3)
