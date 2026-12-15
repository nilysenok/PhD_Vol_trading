"""Only fake metadata and fake mixed text; no actual document interfaces."""
import hashlib,unittest
from metadata import make_lock,valid_path
from projector import Stop
from run import parse_tree

PATH='docs/plany/gibrid/kartochki/K1_SYNTHETIC.md'


def row(ordinal=0,path=PATH,expected='a'*64,amendment='',amend_sha=''):
    return dict(ordinal=ordinal,n=150,pravilo='ART_'+str(ordinal),card=path,card_sha256=expected,
                amendment=amendment,amendment_sha256=amend_sha)


def fake_filter(body,expected,spans):
    if hashlib.sha256(body).hexdigest()!=expected:raise Stop('SyntheticSHAMismatch')
    for start,end in spans:
        if not 0<=start<end<=len(body):raise Stop('SyntheticMaskRange')
    try:return b''.join(body[start:end] for start,end in spans).decode('utf-8')
    except UnicodeDecodeError:raise Stop('SyntheticMaskUTF8')


class ReferenceTests(unittest.TestCase):
    def test_no_blob_interface(self):
        calls=[]
        def metadata_only(path):calls.append(path);return dict(presence='ordinary_file',mode='100644')
        ids,refs,unknown=make_lock([row()],metadata_only)
        self.assertEqual(calls,[PATH]);self.assertEqual(unknown,[])
        self.assertEqual(ids[0]['provenance_status'],'metadata_only')
        self.assertEqual(refs[0]['actual_sha256_status'],'not_read')
        self.assertEqual(refs[0]['section_whitelist'],'[]')
        self.assertEqual(refs[0]['section_status'],'not_authorized')
    def test_bad_paths_never_looked_up(self):
        bad=['/tmp/K1.md','../K1.md','https://example.test/K1.md',PATH+'#x',PATH+';'+PATH,
             PATH.replace('kartochki/','kartochki/sub/'),PATH.replace('K1','K%31'),PATH+' ',
             PATH.replace('K1','K1..'),PATH.replace('/','\\')]
        for path in bad:
            self.assertFalse(valid_path(path))
            def prohibited(_):self.fail('invalid path reached lookup')
            _,refs,unknown=make_lock([row(path=path)],prohibited)
            self.assertEqual(refs[0]['reference_status'],'unknown_reference_format');self.assertEqual(len(unknown),1)
    def test_bad_sha(self):
        for value in ('A'*64,'a'*63,'g'*64):
            _,refs,_=make_lock([row(expected=value)],lambda _:self.fail('invalid sha reached lookup'))
            self.assertEqual(refs[0]['reference_status'],'unknown_expected_sha')
    def test_missing_fields(self):
        for path,value in (('', 'a'*64),(PATH,''),('','')):
            _,refs,_=make_lock([row(path=path,expected=value)],lambda _:self.fail('missing data reached lookup'))
            self.assertEqual(refs[0]['reference_status'],'unknown_missing_reference_field')
    def test_amendment_absent(self):
        ids,_,_=make_lock([row()],lambda _:dict(presence='ordinary_file',mode='100644'))
        self.assertEqual(ids[0]['amendment_status'],'no_recorded_amendment')
    def test_incomplete_amendment(self):
        ids,_,_=make_lock([row(amendment=PATH)],lambda _:dict(presence='ordinary_file',mode='100644'))
        self.assertEqual(ids[0]['amendment_status'],'incomplete_amendment_reference')
        self.assertEqual(ids[0]['provenance_status'],'unknown_document_reference')
    def test_missing_git_object(self):
        _,refs,unknown=make_lock([row()],lambda _:dict(presence='absent_in_pinned_commit',mode=''))
        self.assertEqual(refs[0]['reference_status'],'unknown_absent_in_pinned_commit')
        self.assertEqual(len(unknown),1)
    def test_conflicting_versions(self):
        ids,refs,unknown=make_lock([row(),row(1,expected='b'*64)],
                                  lambda _:dict(presence='ordinary_file',mode='100644'))
        self.assertEqual(len(refs),2);self.assertEqual(len(unknown),2)
        self.assertTrue(all(r['conflict_status']=='conflicting_declared_version' for r in refs))
        self.assertTrue(all(i['provenance_status']=='unknown_document_reference' for i in ids))
    def test_one_reference_for_exact_duplicate(self):
        ids,refs,_=make_lock([row(),row(1)],lambda _:dict(presence='ordinary_file',mode='100644'))
        self.assertEqual(len(refs),1);self.assertEqual(ids[0]['card_reference_id'],ids[1]['card_reference_id'])
    def test_git_modes_metadata_only(self):
        for mode,kind,presence in [('100644','blob','ordinary_file'),('100755','blob','ordinary_file'),
                                   ('120000','blob','prohibited_nonregular_object'),
                                   ('160000','commit','prohibited_nonregular_object')]:
            data=(mode+' '+kind+' '+'a'*40+'\t'+PATH+'\0').encode()
            self.assertEqual(parse_tree(data,PATH)['presence'],presence)
        self.assertEqual(parse_tree(b'',PATH)['presence'],'absent_in_pinned_commit')
    def test_fake_mixed_filter(self):
        before=b'FORBIDDEN_RESULTS\n';formula='x²+y²\n'.encode();after=b'OTHER_PARAGRAPH\n'
        body=before+formula+after
        result=fake_filter(body,hashlib.sha256(body).hexdigest(),[(len(before),len(before)+len(formula))])
        self.assertEqual(result,formula.decode());self.assertNotIn('FORBIDDEN',result)
    def test_fake_filter_sha_refusal(self):
        with self.assertRaises(Stop):fake_filter(b'fake mixed text','0'*64,[(0,1)])
    def test_fake_filter_range_refusal(self):
        body=b'fake'
        with self.assertRaises(Stop):fake_filter(body,hashlib.sha256(body).hexdigest(),[(0,10)])
    def test_fake_filter_utf8_refusal(self):
        body='ж'.encode()
        with self.assertRaises(Stop):fake_filter(body,hashlib.sha256(body).hexdigest(),[(0,1)])


if __name__=='__main__':unittest.main()
