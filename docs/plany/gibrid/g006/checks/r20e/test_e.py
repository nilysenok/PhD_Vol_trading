import unittest,hashlib,io
from copy import deepcopy
from core import COMMIT,scope,hash_one,evaluate,ScopeError
P='docs/plany/gibrid/kartochki/K1.md'
def ref(content=b'fake\n',rid=0,path=P):
 return dict(reference_id=rid,path=path,commit=COMMIT,expected_sha256=hashlib.sha256(content).hexdigest(),git_presence='ordinary_file',reference_status='confirmed_metadata',conflicting_declared_version=False,actual_sha256_status='not_read')
def identity(n=150):return dict(ordinal=n-150,n=n,pravilo='fake',card_reference_id=0,amendment_reference_id=None)
def factory(raw,rc=0):
 def source(*args):
  f=io.BytesIO(raw)
  return f.read,lambda abort:rc
 return source
class Tests(unittest.TestCase):
 def test_exact(self):
  raw=b'fake\n';r=hash_one(ref(raw),lambda *_:('100644','blob',len(raw)),factory(raw))
  self.assertEqual(r['status'],'verified_document_version')
 def test_wrong_version(self):
  r=hash_one(ref(b'one'),lambda *_:('100644','blob',3),factory(b'two'))
  self.assertEqual(r['reason'],'sha_mismatch')
 def test_crlf_not_normalized(self):
  r=hash_one(ref(b'a\n'),lambda *_:('100644','blob',3),factory(b'a\r\n'))
  self.assertEqual(r['reason'],'sha_mismatch')
 def test_opaque_invalid_utf8(self):
  raw=b'\xff\x00\xfe'
  r=hash_one(ref(raw),lambda *_:('100644','blob',len(raw)),factory(raw))
  self.assertEqual(r['status'],'verified_document_version')
 def test_absence(self):
  def no(*_):raise AssertionError('no blob')
  self.assertEqual(hash_one(ref(),lambda *_:None,no)['reason'],'absent')
 def test_symlink_tree_gitlink(self):
  def no(*_):raise AssertionError('no blob')
  for mode,kind in [('120000','blob'),('040000','tree'),('160000','commit')]:
   self.assertEqual(hash_one(ref(),lambda *_:(mode,kind,0),no)['reason'],'not_ordinary_file')
 def test_wrong_tree_material(self):
  r=hash_one(ref(b'right'),lambda *_:('100644','blob',5),factory(b'wrong'))
  self.assertEqual(r['reason'],'sha_mismatch')
 def test_truncated(self):
  r=hash_one(ref(b'abcdef'),lambda *_:('100644','blob',6),factory(b'abc'))
  self.assertEqual(r['reason'],'incomplete_stream');self.assertIsNone(r['actual_sha256'])
 def test_returncode(self):
  r=hash_one(ref(),lambda *_:('100644','blob',5),factory(b'fake\n',1))
  self.assertEqual(r['reason'],'blob_return_code')
 def test_exception_sanitized(self):
  done=[]
  def source(*_):
   def read(_):raise OSError('secret forbidden contents')
   return read,lambda abort:done.append(abort)
  r=hash_one(ref(),lambda *_:('100644','blob',5),source)
  self.assertEqual(r['reason'],'stream_error');self.assertEqual(done,[True]);self.assertNotIn('secret',str(r))
 def test_scope_before_material(self):
  r=ref();r['path']='outside.md'
  def no(*_):raise AssertionError('must stop before access')
  with self.assertRaises(ScopeError):evaluate([r],[identity()],no,no,False)
 def test_wrong_commit_before_read(self):
  r=ref();r['commit']='HEAD'
  with self.assertRaises(ScopeError):scope([r],[identity()],False)
 def test_unconfirmed_and_conflict(self):
  for field,value in [('git_presence','absent'),('conflicting_declared_version',True),('reference_status','unknown')]:
   r=ref();r[field]=value
   with self.assertRaises(ScopeError):scope([r],[identity()],False)
 def test_full_scope_guard(self):
  with self.assertRaises(ScopeError):scope([ref()],[identity()])
 def test_unknown_reference(self):
  i=identity();i['card_reference_id']=7
  with self.assertRaises(ScopeError):scope([ref()],[i],False)
 def test_link_several_names(self):
  calls=[]
  def meta(*args):calls.append(args);return '100644','blob',5
  rr,ii=evaluate([ref()],[identity(),identity(151)],meta,factory(b'fake\n'),False)
  self.assertEqual(len(calls),1);self.assertEqual(len(ii),2)
  self.assertTrue(all(x['card_status']=='verified_document_version' for x in ii))
  self.assertTrue(all(x['amendment_status']=='no_recorded_amendment' for x in ii))
 def test_unknown_propagates_all_names(self):
  rr,ii=evaluate([ref()],[identity(),identity(151)],lambda *_:('100644','blob',5),factory(b'other'),False)
  self.assertTrue(all(x['card_status']=='unknown' for x in ii))
 def test_keep_other_checks(self):
  rr=[ref(),ref(b'good',1,P.replace('K1','K2'))]
  i=identity(151);i['card_reference_id']=1
  def source(c,p):return factory(b'wrong' if p==P else b'good')(c,p)
  out,ids=evaluate(rr,[identity(),i],lambda c,p:('100644','blob',5 if p==P else 4),source,False)
  self.assertEqual([x['status'] for x in out],['unknown','verified_document_version'])
 def test_duplicate_path(self):
  with self.assertRaises(ScopeError):scope([ref(),ref(rid=1)],[identity()],False)
 def test_empty_blob(self):
  r=hash_one(ref(b''),lambda *_:('100644','blob',0),factory(b''))
  self.assertEqual(r['status'],'verified_document_version')
if __name__=='__main__':unittest.main()
