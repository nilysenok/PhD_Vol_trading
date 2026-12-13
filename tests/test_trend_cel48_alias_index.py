"""Old-compatible metadata API checks; boundary cases target published newpolicy."""
import json
from pathlib import Path
import pytest
from alias_index_fixtures48 import fixture
from adapter_recovery48 import module
from alias_index_fixtures48 import complete_metadata

@pytest.fixture
def api(tmp_path,monkeypatch):
 c=module('cel_resume48');r=module('cel_run');f=fixture(tmp_path);monkeypatch.setattr(r,'CEL',f.cel)
 return c,f


def test_old_relative_default_onehop_and_fresh_destination(api):
 c,f=api;raw={str(f.a):'b',str(f.b):'c'}
 aliases=c._aliases(raw)
 assert c._path('a',aliases)==f.b and c._path('unaliased',aliases)==f.cel/'unaliased'
 fresh={str(f.key):str(f.dest)}
 assert c._path(f.key,c._aliases(fresh))==f.a
 f.dest.unlink();f.dest.symlink_to(f.b)
 assert c._path(f.key,c._aliases(fresh))==f.b


def test_old_public_global_duplicates_private_only_matching_ambiguity(api):
 c,f=api;raw={str(f.key):str(f.a),str(f.link):str(f.a)}
 with pytest.raises(ValueError):c._aliases(raw)
 with pytest.raises(ValueError):c._path(f.key,raw)
 assert c._path('unrelated',raw)==f.cel/'unrelated'


@pytest.mark.parametrize('bad',[None,[],{'relative':'a'},{Path('/absolute'):'a'},{'/absolute':None},{'/absolute':''}])
def test_old_wire_types_ordinary_not_unitblocked(api,bad):
 c,_=api
 with pytest.raises((ValueError,TypeError)):c._aliases(bad)


def test_independent_public_calls_rehash_after_physical_SHA_mutation(tmp_path,monkeypatch):
 c,out,_=complete_metadata(tmp_path,monkeypatch,padding=0)
 assert c.RES.validate_composite48(out,c.names)==out
 (c.out/c.names[0]/'daily.parquet').write_bytes(b'changed UNIT metadata after valid call')
 with pytest.raises(ValueError):c.RES.validate_composite48(out,c.names)


@pytest.mark.parametrize('kind',['key_symlink','raw_map'])
def test_public_key_boundary_persistent_mutation_rejected(tmp_path,monkeypatch,kind):
 c,out,_=complete_metadata(tmp_path,monkeypatch,padding=0)
 keyA=tmp_path/'key_namespace_A';keyB=tmp_path/'key_namespace_B';keyA.write_text('A');keyB.write_text('B')
 key=tmp_path/'key_namespace_symlink';key.symlink_to(keyA)
 plan=json.loads(c.plan.read_text());plan['aliases'][str(key)]='unused_relative_target'
 c.plan.write_text(json.dumps(plan,sort_keys=True));out['proof_aliases']=plan['aliases'];out['lineage']['recovery_plan_sha256']=__import__('hashlib').sha256(c.plan.read_bytes()).hexdigest()
 marker=tmp_path/'proof/shared_ancestor.py';original=Path.read_bytes;armed=True
 def read(self,*a,**kw):
  nonlocal armed
  value=original(self,*a,**kw)
  if armed and self==marker:
   armed=False
   if kind=='key_symlink':key.unlink();key.symlink_to(keyB)
   else:out['proof_aliases'][str(tmp_path/'new_key_mid_validation')]='new_destination'
  return value
 monkeypatch.setattr(Path,'read_bytes',read)
 with pytest.raises(ValueError):c.RES.validate_composite48(out,c.names)
 assert not armed,'mutation hook must reach real SHA read during validation'

import os
def test_public_composite_context_linear_resolve_budget(tmp_path,monkeypatch):
 c,out,work=complete_metadata(tmp_path,monkeypatch)
 original=Path.resolve;calls=0
 def counted(self,*a,**kw):
  nonlocal calls
  calls+=1;return original(self,*a,**kw)
 with monkeypatch.context() as m:
  m.setattr(Path,'resolve',counted)
  got=c.RES.validate_composite48(out,c.names)
 assert got==out and type(got['proof_aliases']) is dict
 budget=32*(work['aliases']+work['pin_units'])+256
 record=dict(scope='REAL PUBLIC VALIDATOR ON INERT PHYSICAL META FIXTURE; NOT FINANCIAL MODEL',work=work,Path_resolve_calls=calls,linear_budget=budget,models_called=0,validator_stubbed=False,hash_cached=False)
 report=Path(os.environ.get('ALIAS48_MEASUREMENT_PATH',str(tmp_path/'resolve_measurement.json')))
 with report.open('x') as handle:handle.write(json.dumps(record,indent=2)+'\n')
 assert calls<=budget,record


"""Actual nested genuine-copy metadata code; inert files, never financial imports."""
import ast,hashlib,json,os,shutil
from pathlib import Path
import pytest
SOURCE=Path(os.environ.get('TRANSPORT48_SOURCE',str(Path(__file__).with_name('adapter_recovery48.py'))))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def copier(source,target,aliases):
 tree=ast.parse(SOURCE.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='portable_composite48')
 nodes=[];active=False
 for n in fn.body:
  if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='original_aliases' for t in n.targets):active=True
  if isinstance(n,ast.FunctionDef) and n.name=='obj':break
  if active:nodes.append(n)
 env=dict(Path=Path,sha=sha,shutil=shutil,source=source,target=target,out={'proof_aliases':aliases})
 exec(compile(ast.Module(body=nodes,type_ignores=[]),'<actual nested copier metadata>','exec'),env)
 return env
@pytest.fixture
def files(tmp_path):
 source=tmp_path/'source';source.mkdir();target=tmp_path/'copy';target.mkdir();logical=tmp_path/'logical';logical.write_bytes(b'proof')
 alias=tmp_path/'logical_alias';alias.symlink_to(logical);archive=source/'canonical.txt';archive.write_bytes(b'proof')
 return source,target,logical,alias,archive

def test_equivalent_logical_insertion_sameSHA_stays_unique(files):
 s,t,p,a,archive=files;e=copier(s,t,{str(p.resolve()):str(archive)})
 e['clone'](str(a),sha(archive))
 keys=[str(Path(k).resolve()) for k in e['aliases']]
 assert len(keys)==len(set(keys))==1
 assert sha(next(iter(e['aliases'].values())))==sha(archive)

def test_normalized_origin_uses_canonical_onehop_not_historical_file(files):
 s,t,p,a,archive=files;p.write_bytes(b'historical may differ')
 e=copier(s,t,{str(p.resolve()):str(archive)})
 copied=e['clone'](str(a),sha(archive));assert sha(copied)==sha(archive)

def test_conflicting_expected_SHA_rejected(files):
 s,t,p,a,archive=files;e=copier(s,t,{str(p.resolve()):str(archive)})
 e['clone'](str(p),sha(archive))
 with pytest.raises(ValueError):e['clone'](str(a),'0'*64)

def test_original_duplicate_normalized_aliases_rejected(files):
 s,t,p,a,archive=files
 with pytest.raises(ValueError):copier(s,t,{str(p):str(archive),str(a):str(archive)})
