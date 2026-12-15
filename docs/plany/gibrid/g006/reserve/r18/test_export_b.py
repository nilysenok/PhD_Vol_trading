"""Synthetic R18-B validation only, no historical input access."""
import copy,csv,io,gzip,unittest
from types import SimpleNamespace
from export_b import transform,packed_csv,KEYS,METRICS,check_digest


def fixture(ledger=False):
    rows=[]
    for branch,block,h in sorted(KEYS):
        r=dict(branch=branch,block=block,h=h,reason='missing_feature_name',n='',zero_residual='')
        if ledger:r.update(kind='feature_diag',rule='z_hat/z_bar',ticker='ALL',estimate='none')
        for k in METRICS:
            for tail in ('','_lo','_hi','_status','_reason'):r[k+tail]=''
        rows.append(r)
    warm=copy.deepcopy(rows[0]);warm['block']='2015Q2';warm['reason']='unchanged_warm'
    rows.insert(1,warm)
    return list(rows[0]),rows


class ExportBTests(unittest.TestCase):
    def test_exact_changes_ledger(self):
        f,r=fixture(True);out,c=transform(f,r,True)
        self.assertEqual(len(c),2);self.assertEqual(out[1],r[1]);self.assertEqual(r[0]['n'],'')
        self.assertEqual(sum(a[k]!=b[k] for a,b in zip(r,out) for k in f),28)
    def test_application(self):
        f,r=fixture();out,_=transform(f,r,False)
        self.assertEqual(out[0]['n'],'0');self.assertEqual(out[0]['R2_status'],'NA')
        self.assertEqual(out[0]['R2'],'');self.assertEqual(out[0]['R2_reason'],'missing_feature_name')
    def test_duplicate(self):
        f,r=fixture();r.append(copy.deepcopy(r[0]))
        with self.assertRaises(AssertionError):transform(f,r,False)
    def test_nonempty_status(self):
        f,r=fixture();r[0]['R2_status']='exact'
        with self.assertRaises(AssertionError):transform(f,r,False)
    def test_reason(self):
        f,r=fixture();r[0]['reason']='other'
        with self.assertRaises(AssertionError):transform(f,r,False)
    def test_unexpected_identity(self):
        f,r=fixture(True);r[0]['rule']='other'
        with self.assertRaises(AssertionError):transform(f,r,True)
    def test_missing(self):
        f,r=fixture()
        with self.assertRaises(AssertionError):transform(f,r[:2],False)
    def test_wrong_sha(self):
        fake=SimpleNamespace(read_bytes=lambda:b'synthetic only')
        with self.assertRaises(AssertionError):check_digest(fake,'0'*64)
    def test_order_and_roundtrip(self):
        f,r=fixture();out,_=transform(f,r,False)
        raw=packed_csv(f,out);reader=csv.DictReader(io.StringIO(gzip.decompress(raw).decode()))
        self.assertEqual(reader.fieldnames,f);self.assertEqual(list(reader),out)
        self.assertEqual(raw,packed_csv(f,out))

if __name__=='__main__':unittest.main()
