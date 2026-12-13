"""Metadata transport regressions; no financial engine invocation or real inputs."""
import ast,json,shutil,sys,hashlib,os
from pathlib import Path
import pytest
PREP=Path(__file__).resolve().parent
sys.path.insert(0,str(PREP));sys.path.append(str(Path(os.environ.get('TREND48_TEST_ROOT',PREP.parent))/'tests'))
from trend_copy48 import prepare_copy48
from alias_index_fixtures48 import complete_metadata
from adapter_recovery48 import portable_composite48


def copy(number,src,dst):
 tree=ast.parse((PREP/f'test_trend_cel{number}.py').read_text())
 env=dict(shutil=shutil,prepare_copy48=prepare_copy48)
 if number==12:
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='copy_with_opening')
  loop=next(n for n in fn.body if isinstance(n,ast.For))
  hook=next(n for n in fn.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and getattr(n.value.func,'id','')=='prepare_copy48')
  env.update(CEL_DIR=src,tmp=dst);nodes=[loop,hook]
 else:
  nodes=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='copy_dir')]
 exec(compile(ast.Module(body=nodes,type_ignores=[]),'<actual new legacy metadata helper>','exec'),env)
 if number!=12:env['copy_dir'](src,dst)


def bind(c,root,mp):
 mp.setattr(c.RUN.R,'CEL',root)
 for attr,leaf in [('OUTCOMES48','outcomes48.json'),('CENSUS48','terminal_census48.json'),('SELECTION48','selection48.csv'),('VOL48','vol_krug48.json')]:mp.setattr(c.RUN,attr,root/leaf)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

@pytest.mark.parametrize('version',[None,'declared24-partial-family48-v1','unrelated'])
def test_old_noncomposite_branch_untouched(tmp_path,version):
 src=tmp_path/'source';dst=tmp_path/'copy';src.mkdir();dst.mkdir()
 if version is not None:(src/'outcomes48.json').write_text(json.dumps({'version':version}))
 assert prepare_copy48(src,dst) is None and list(dst.iterdir())==[]

@pytest.mark.parametrize('number',[12,13,14])
def test_actual_copy_hook_savedvalidator_and_genuine_secondcall_idempotent(tmp_path,monkeypatch,number):
 c,out,_=complete_metadata(tmp_path,monkeypatch,padding=0)
 assert c.RES.validate_composite48(out,c.names)==out
 source_doc=c.out.parent/'CEL_KRUG48.md';source_doc.write_text('# Authentic UNIT DOC proof, not generated financial report\n')
 source_before={str(p.relative_to(c.out)):sha(p) for p in c.out.rglob('*') if p.is_file()}
 dst=tmp_path/'separate_COPY';dst.mkdir();copy(number,c.out,dst);bind(c,dst,monkeypatch)
 first=json.loads((dst/'outcomes48.json').read_text())
 copied_doc=dst.parent/'CEL_KRUG48.md';assert copied_doc.read_bytes()==source_doc.read_bytes();doc_mtime=copied_doc.stat().st_mtime_ns
 assert c.RUN.validate_saved_outcomes48(first,c.names)==first
 assert not (dst/c.G.CONTROL).is_symlink()
 assert (dst/c.G.CONTROL/'daily.parquet').resolve().is_relative_to(dst.resolve())
 before={str(p.relative_to(dst)):sha(p) for p in dst.rglob('*') if p.is_file()}
 # New genuine fixture retains its explicit second portable call, unchanged.
 second,receipt=portable_composite48(c.out,dst)
 assert second==first and receipt['no_native_generation'] is True
 assert prepare_copy48(c.out,dst)[0]==second
 assert copied_doc.read_bytes()==source_doc.read_bytes() and copied_doc.stat().st_mtime_ns==doc_mtime
 assert c.RUN.validate_saved_outcomes48(second,c.names)==second
 assert {str(p.relative_to(dst)):sha(p) for p in dst.rglob('*') if p.is_file()}==before
 assert {str(p.relative_to(c.out)):sha(p) for p in c.out.rglob('*') if p.is_file()}==source_before


def test_bad_proof_rejected_not_silently_discarded(tmp_path,monkeypatch):
 c,out,_=complete_metadata(tmp_path,monkeypatch,padding=0)
 plan=json.loads(c.plan.read_text());native=next(iter(out['native_proof'].values()));Path(native['path']).write_bytes(b'changed proof')
 dst=tmp_path/'separate_COPY';dst.mkdir()
 with pytest.raises(ValueError):copy(14,c.out,dst)


# Extra doc-only policy fixtures do not create a financial source namespace.
def doc_fixture(tmp_path):
 source=tmp_path/'source'/'cel';source.mkdir(parents=True)
 target=tmp_path/'target'/'cel';target.mkdir(parents=True)
 doc=source.parent/'CEL_KRUG48.md';doc.write_text('# Authentic UNIT document bytes\n')
 return source,target,doc

def test_doc_authentic_copy_and_identical_reuse(tmp_path):
 from trend_copy48 import copy_doc48
 source,target,doc=doc_fixture(tmp_path);out=copy_doc48(source,target)
 assert out.read_bytes()==doc.read_bytes();before=out.stat().st_mtime_ns
 assert copy_doc48(source,target)==out and out.stat().st_mtime_ns==before

def test_doc_existing_bad_rejected_without_overwrite(tmp_path):
 from trend_copy48 import copy_doc48
 source,target,doc=doc_fixture(tmp_path);out=target.parent/'CEL_KRUG48.md';out.write_text('different')
 with pytest.raises(ValueError):copy_doc48(source,target)
 assert out.read_text()=='different'

def test_doc_missing_source_no_ROOT_fallback(tmp_path):
 from trend_copy48 import copy_doc48
 source,target,doc=doc_fixture(tmp_path);doc.unlink()
 with pytest.raises(FileNotFoundError):copy_doc48(source,target)
 assert not (target.parent/'CEL_KRUG48.md').exists()

def test_doc_ROOT_target_refused_before_write(tmp_path,monkeypatch):
 from trend_copy48 import copy_doc48
 import adapter_recovery48 as AR
 source,target,doc=doc_fixture(tmp_path);monkeypatch.setattr(AR.A,'ROOT',target.parent)
 with pytest.raises(ValueError):copy_doc48(source,target)
 assert not (target.parent/'CEL_KRUG48.md').exists()

def test_CMD_active_COPY_no_RUN_global_rebind(tmp_path,monkeypatch):
 from types import SimpleNamespace
 from adapter_recovery48 import module
 c,out,_=complete_metadata(tmp_path,monkeypatch,padding=0)
 (c.out.parent/'CEL_KRUG48.md').write_text('# Authentic UNIT DOC proof\n')
 CMD=module('cel_cmd48');assert CMD._outcomes(SimpleNamespace(name=c.names))==out
 before={n:getattr(c.RUN,n) for n in ('OUTCOMES48','CENSUS48','SELECTION48','VOL48')}
 original=c.RUN.R.CEL;target=tmp_path/'active_COPY';target.mkdir();copy(14,c.out,target)
 copied=json.loads((target/'outcomes48.json').read_text())
 monkeypatch.setattr(c.RUN.R,'CEL',target)
 try:
  assert CMD._outcomes(SimpleNamespace(name=c.names))==copied
  assert {n:getattr(c.RUN,n) for n in before}==before
 finally:c.RUN.R.CEL=original


def test_saved_paths_fresh_ALL4_control_DOC_foreign_before_IO(tmp_path,monkeypatch):
 from adapter_recovery48 import module
 RUN=module('cel_run48');before={n:getattr(RUN,n) for n in ('OUTCOMES48','CENSUS48','SELECTION48','VOL48')}
 a=tmp_path/'A'/'cel';b=tmp_path/'B'/'cel';monkeypatch.setattr(RUN.R,'CEL',a);pa=RUN.saved_paths48()
 monkeypatch.setattr(RUN.R,'CEL',b);pb=RUN.saved_paths48()
 assert pa['CEL']==a and pb['CEL']==b and pa is not pb
 expected={'OUTCOMES48':'outcomes48.json','CENSUS48':'terminal_census48.json','SELECTION48':'selection48.csv','VOL48':'vol_krug48.json','CONTROL48':'control48.json'}
 assert all(pa[k]==a/v and pb[k]==b/v for k,v in expected.items())
 assert pa['DOC48']==a.parent/'CEL_KRUG48.md' and pb['DOC48']==b.parent/'CEL_KRUG48.md'
 with monkeypatch.context() as local:
  def no(*a,**kw):raise AssertionError('foreign namespace read before rejection')
  local.setattr(Path,'read_text',no)
  with pytest.raises(ValueError):RUN.validate_saved_paths48(pa)
 assert {n:getattr(RUN,n) for n in before}==before
