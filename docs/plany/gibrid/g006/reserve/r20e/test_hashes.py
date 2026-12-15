"""Synthetic byte streams and metadata only, never repository documents."""
import hashlib,io,unittest
from hasher import digest
from core import COMMIT,Stop,scope,tree,verdict,identifier_results


def fixture():
    refs=[dict(reference_id='r'+str(i),path='docs/plany/gibrid/kartochki/K'+str(i)+'_SYNTH.md',
               commit=COMMIT,expected_sha256='a'*64,reference_status='metadata_only',
               git_presence='ordinary_file',conflict_status='none',actual_sha256_status='not_read') for i in range(122)]
    ids=[dict(ordinal=str(i),n=str(150+i//3),pravilo='ART_'+str(i%3),
              card_reference_id='r'+str(i%122),amendment_reference_id='none') for i in range(1053)]
    return refs,ids


class HashTests(unittest.TestCase):
    def test_exact(self):
        raw=b'SYNTHETIC\x00\xff';r=digest(io.BytesIO(raw))
        self.assertEqual(verdict(hashlib.sha256(raw).hexdigest(),r,len(raw)),'verified_sha256')
    def test_other_version(self):
        r=digest(io.BytesIO(b'artificial v2'))
        self.assertEqual(verdict(hashlib.sha256(b'artificial v1').hexdigest(),r,13),'unknown_sha256_mismatch')
    def test_crlf_is_not_normalized(self):
        a=digest(io.BytesIO(b'artificial\n'));b=digest(io.BytesIO(b'artificial\r\n'))
        self.assertNotEqual(a['sha256'],b['sha256']);self.assertEqual(b['bytes_read'],a['bytes_read']+1)
    def test_no_decoding(self):
        class Opaque(bytes):
            def decode(self,*a,**k):raise AssertionError('not permitted')
        class Source:
            def __init__(self):self.first=True
            def read(self,n):
                if self.first:self.first=False;return Opaque(b'\xff\xfe\x00')
                return b''
        self.assertEqual(digest(Source())['bytes_read'],3)
    def test_cut_stream(self):
        r=digest(io.BytesIO(b'short'))
        self.assertEqual(verdict(r['sha256'],r,99),'unknown_incomplete_stream')
    def test_producer_exit(self):
        r=digest(io.BytesIO(b'artificial'))
        self.assertEqual(verdict(r['sha256'],r,10,producer_code=1),'unknown_stream_failure')
    def test_worker_exit(self):
        self.assertEqual(verdict('a'*64,None,10,hasher_code=1),'unknown_stream_failure')
    def test_stream_exception(self):
        class Broken:
            def read(self,n):raise IOError('SYNTHETIC_PRIVATE_TEXT')
        with self.assertRaises(IOError):digest(Broken())
    def test_full_scope(self):scope(*fixture())
    def test_outside_D(self):
        refs,ids=fixture();ids[0]['card_reference_id']='outside'
        with self.assertRaises(Stop):scope(refs,ids)
    def test_external_path(self):
        refs,ids=fixture();refs[0]['path']='/another/copy/K1.md'
        with self.assertRaises(Stop):scope(refs,ids)
    def test_other_commit(self):
        refs,ids=fixture();refs[0]['commit']='b'*40
        with self.assertRaises(Stop):scope(refs,ids)
    def test_duplicate_path(self):
        refs,ids=fixture();refs[1]['path']=refs[0]['path']
        with self.assertRaises(Stop):scope(refs,ids)
    def test_missing(self):self.assertIsNone(tree(b'','docs/plany/gibrid/kartochki/K1_SYNTH.md'))
    def test_tree_substitution(self):
        data=b'100644 blob '+b'a'*40+b'\tdocs/plany/gibrid/kartochki/K2_SYNTH.md\0'
        with self.assertRaises(Stop):tree(data,'docs/plany/gibrid/kartochki/K1_SYNTH.md')
    def test_symlink_forbidden(self):
        path='docs/plany/gibrid/kartochki/K1_SYNTH.md'
        data=b'120000 blob '+b'a'*40+b'\t'+path.encode()+b'\0'
        with self.assertRaises(Stop):tree(data,path)
    def test_regular(self):
        path='docs/plany/gibrid/kartochki/K1_SYNTH.md'
        data=b'100644 blob '+b'a'*40+b'\t'+path.encode()+b'\0'
        self.assertEqual(tree(data,path),'a'*40)
    def test_shared_reference_propagation(self):
        ids=[dict(ordinal=str(i),n='150',pravilo='ART_'+str(i),card_reference_id='shared',
                  amendment_reference_id='none') for i in range(2)]
        rows=identifier_results(ids,{'shared':dict(status='unknown_sha256_mismatch')})
        self.assertTrue(all(r['version_status']=='unknown_document_version' for r in rows))
    def test_amendment_distinct(self):
        ids=[dict(ordinal='0',n='150',pravilo='ART',card_reference_id='card',amendment_reference_id='amend')]
        rows=identifier_results(ids,{'card':dict(status='verified_sha256'),'amend':dict(status='unknown_missing_object')})
        self.assertEqual(rows[0]['card_status'],'verified_sha256')
        self.assertEqual(rows[0]['version_status'],'unknown_document_version')


if __name__=='__main__':unittest.main()
