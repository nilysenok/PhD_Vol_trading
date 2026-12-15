import csv,io,unittest,hashlib
from projector import HEADER,pairs,collect,canonical,ProjectionError
from metadata import build,valid_path,presence,COMMIT
P='docs/plany/gibrid/kartochki/K1_test.md';S='a'*64

def data(rows):
    out=io.StringIO();w=csv.writer(out,lineterminator='\n');w.writerows(rows)
    return HEADER+out.getvalue().encode()
def row(n=150,name='x',p=P,s=S,a='',ash=''):
    r=['NEVER_DECODE']*17
    for j,v in zip((0,1,11,12,13,14),(str(n),name,p,s,a,ash)):r[j]=v
    return r
def parse(b,full=False):return collect(pairs(io.BytesIO(b).read1),full)
def ordinary(commit,p):return b'100644 blob '+b'0'*40+b'\t'+p.encode()+b'\0'
class Tests(unittest.TestCase):
    def test_six_fields_only(self):
        b=data([row()]).replace(b'NEVER_DECODE',b'\xff')
        rows,_,_=collect(pairs(lambda f=io.BytesIO(b):f.read(1)),False)
        self.assertEqual(rows,[(150,'x',P,S,'','')]);self.assertNotIn(b'NEVER',canonical(rows))
    def test_quoted_unicode_newline(self):
        r=row(name='ю,\n"x');f=io.BytesIO(data([r]));a=collect(pairs(lambda:f.read(1)),False)[0]
        self.assertEqual(a[0][1],r[1])
    def test_header_stop(self):
        f=io.BytesIO(HEADER.replace(b'n,pravilo',b'pravilo,n')+b'SECRET')
        with self.assertRaises(ProjectionError):list(pairs(lambda:f.read(1)))
        self.assertEqual(f.tell(),len(HEADER))
    def test_identical_duplicate(self):
        f=io.BytesIO(data([row(),row()]));a,d,n=collect(pairs(lambda:f.read(1)),False)
        self.assertEqual((len(a),d,n),(1,1,2))
    def test_conflicting_duplicate_stop(self):
        f=io.BytesIO(data([row(),row(s='b'*64)]))
        with self.assertRaises(ProjectionError) as e:collect(pairs(lambda:f.read(1)),False)
        self.assertEqual(e.exception.kind,'inconsistent_duplicate_reference')
    def test_all_roster_and_order(self):
        rr=[row(n,str(k)) for n in range(150,501) for k in range(3)]
        f=io.BytesIO(data(rr));a,d,n=collect(pairs(lambda:f.read(1)))
        self.assertEqual((len(a),d,n),(1053,0,1053));self.assertTrue(canonical(a,True).startswith(b'ordinal,n,pravilo\n0,150,0\n'))
    def test_coverage(self):
        with self.assertRaises(ProjectionError):collect(iter([(150,'x',P,S,'','')]))
    def test_bad_integer(self):
        for n in ('149','501','150.0','+150',' 150'):
            f=io.BytesIO(data([row(n=n)]))
            with self.assertRaises(ProjectionError):collect(pairs(lambda:f.read(1)),False)
    def test_bad_names_not_normalized(self):
        f=io.BytesIO(data([row(name=' x ')]));a=collect(pairs(lambda:f.read(1)),False)[0]
        self.assertEqual(a[0][1],' x ')
    def test_paths(self):
        self.assertTrue(valid_path(P))
        for p in (P+'#a','https://x',P+';'+P,P.replace('K1_test','../K1'),P.replace('/K1','/sub/K1'),' '+P,P.replace('K1','K%31')):self.assertFalse(valid_path(p))
    def test_presence(self):
        self.assertEqual(presence(b'',P),'absent_in_pinned_commit')
        for mode,kind in ((b'120000',b'blob'),(b'160000',b'commit'),(b'040000',b'tree')):
            self.assertEqual(presence(mode+b' '+kind+b' '+b'0'*40+b'\t'+P.encode()+b'\0',P),'not_ordinary_file')
    def test_metadata_only(self):
        calls=[]
        def resolver(c,p):calls.append((c,p));return ordinary(c,p)
        ids,refs=build([(150,'x',P,S,'','')],resolver)
        self.assertEqual(calls,[(COMMIT,P)]);self.assertEqual(refs[0]['actual_sha256_status'],'not_read')
        self.assertEqual(refs[0]['section_whitelist'],[]);self.assertEqual(ids[0]['amendment_status'],'no_recorded_amendment')
    def test_unknowns_not_opened(self):
        def forbidden(*args):raise AssertionError('must not call')
        ids,refs=build([(150,'x','https://invalid',S,'','')],forbidden)
        self.assertEqual(refs[0]['reference_status'],'unknown_reference_format')
    def test_empty_and_bad_sha(self):
        ids,refs=build([(150,'x','',S,P,''),(151,'y',P.replace('K1','K2'),'A'*64,'','')],ordinary)
        self.assertEqual([r['reference_status'] for r in refs],['missing_card_reference','incomplete_amendment_reference','unknown_expected_sha'])
    def test_conflict_and_stable_id(self):
        ids,refs=build([(150,'x',P,S,P,S),(151,'y',P,'b'*64,'','')],ordinary)
        self.assertEqual(len(refs),2);self.assertEqual(ids[0]['card_reference_id'],ids[0]['amendment_reference_id'])
        self.assertTrue(all(r['conflicting_declared_version'] for r in refs))
    def test_absence_preserves_identifier(self):
        ids,refs=build([(150,'x',P,S,'','')],lambda *_:b'')
        self.assertEqual(len(ids),1);self.assertEqual(refs[0]['git_presence'],'absent_in_pinned_commit')
    def test_discarded_multiline(self):
        r=row();r[3]='discarded,\n"quoted"'
        f=io.BytesIO(data([r]));a=collect(pairs(lambda:f.read(1)),False)[0]
        self.assertNotIn(b'discarded',canonical(a))
    def test_malformed_csv(self):
        for b in (HEADER+b'"unclosed',HEADER+b'150,"x"bad,'+b','*15,HEADER+b'150,x\rBAD'):
            f=io.BytesIO(b)
            with self.assertRaises(ProjectionError):collect(pairs(lambda:f.read(1)),False)
    def test_other_commit_is_not_resolved(self):
        calls=[]
        build([(150,'x',P,S,'','')],lambda c,p:(calls.append(c) or b''))
        self.assertEqual(calls,[COMMIT])
    def test_synthetic_future_mask(self):
        raw=b'private-before\nFORMULA\nprivate-after'
        def masked(blob,sha,spans):
            if hashlib.sha256(blob).hexdigest()!=sha:raise ValueError('sha')
            if any(not 0<=a<=b<=len(blob) for a,b in spans):raise ValueError('span')
            return b''.join(blob[a:b] for a,b in spans).decode('utf8')
        lo=raw.index(b'FORMULA');sha=hashlib.sha256(raw).hexdigest()
        self.assertEqual(masked(raw,sha,[(lo,lo+7)]),'FORMULA')
        with self.assertRaises(ValueError):masked(raw,'0'*64,[(lo,lo+7)])
        with self.assertRaises(ValueError):masked(raw,sha,[(0,1000)])
if __name__=='__main__':unittest.main()
