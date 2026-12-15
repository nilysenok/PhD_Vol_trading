import gzip,tempfile,unittest
from fractions import Fraction as Q
from pathlib import Path
import test_replay_integration as integration
from ledger18 import block
from serialize18 import rows,flatten,csv_gzip,seal
from account18 import level
from numeric import Expression as E,binary
from composition import NAMES
from export18 import metric

class CertificateTests(unittest.TestCase):
    def test_registered_artificial_export(self):
        rr,models=integration.IntegrationTests().fixture()
        records=rows(block(rr,rr,models,'E2016','2016',True,True))
        self.assertEqual(len(records),288)
        for r in records:
            for k,v in r.items():
                if k.endswith('_status')and v in ('exact','interval'):
                    field=k[:-7]
                    self.assertLessEqual(Q(r[field+'_lo']),Q(r[field]));self.assertLessEqual(Q(r[field]),Q(r[field+'_hi']))
                    self.assertEqual(Q(r[field]),(Q(r[field+'_lo'])+Q(r[field+'_hi']))/2)
    def test_rmse_mean_personal_not_global(self):
        rr=[]
        for i,n in enumerate(NAMES):
            y=Q(i+1)
            rr.append(dict(ticker=n,date='2016-01-05',tp='2016-02-05',y=y,weight=Q(1,17),pred={'m':{'f':Q(1)}},mu={'f':Q(1)}))
        a,n=level(rr,'m','f');self.assertEqual(Q(a['rmse']['point']),8)
        self.assertNotEqual(a['mse'].value,Q(64))
    def test_named_within_sum_including_rational(self):
        rr,models=integration.IntegrationTests().fixture()
        more=[]
        for r in rr:
            r=dict(r);r.update(s='2016-01-07',tp='2016-02-07',Y=r['Y']*1.25);more.append(r)
        out=block(rr+more,rr+more,models,'E2016','2016',True,True)
        for menu in ('S','C'):
            for pair in ('J/R','J/E','J/L','E/R','L/R','E/L'):
                group=[r for r in out if r['key'][4]==menu+':'+pair]
                total=next(r['values']for r in group if r['key'][3]=='contrast')
                names=[r['values']for r in group if r['key'][3]=='name']
                self.assertEqual((sum((r['D']for r in names),E())-total['m17']).sign(),0)
                self.assertEqual((sum((r['within_gain']for r in names),E())-total['within']).sign(),0)
                for r in names:self.assertEqual((r['D']-r['P']-r['J_cov']).sign(),0)
    def test_deterministic_gzip_and_exact_midpoint(self):
        records=[flatten(dict(x=Q(1,3),y=Q(0),absent=None,reason='test_NA'))]
        with tempfile.TemporaryDirectory()as d:
            a,b=(Path(d)/x for x in ('a.gz','b.gz'))
            self.assertEqual(csv_gzip(a,records),csv_gzip(b,records));self.assertEqual(a.read_bytes(),b.read_bytes())
            self.assertEqual(a.read_bytes()[4:8],b'\0'*4)
    def test_seal_h_integer_and_value_bits(self):
        q=[dict(ticker='AFLT',s='2016-01-05')]
        a=seal('E2016','2016','S_R',q,[1.]);b=seal('E2016','2016','S_R',q,[1.+2**-52])
        self.assertEqual(a['index_sha256'],b['index_sha256']);self.assertNotEqual(a['sha256'],b['sha256'])
        with self.assertRaises(ValueError):seal('E2016','2016','S_R',q,[float('nan')])
    def test_mean_clip_strict_not_equal(self):
        from stats18 import mean_diag,weighted
        rr,models=integration.IntegrationTests().fixture();rr=weighted(rr)
        for r in rr:r['answer']['mu'][0]=min(r['B'],r['XP'])
        a=mean_diag(rr,'R');self.assertEqual(a['clip_low'],0);self.assertEqual(a['clip_high'],0)
        for r in rr:r['answer']['mu'][0]=0.
        a=mean_diag(rr,'R');self.assertEqual(a['mu_zero'],17);self.assertEqual(a['clip_low'],17)
    def test_closed_all_source_entrypoints(self):
        import source18
        from unittest.mock import patch
        with patch('source18.Path.exists',return_value=False):
            for fn,arg in ((source18.read_before,'2017-01-01'),(source18.scan_prefix,2016),(source18.independent_teacher,'2016-01-01')):
                with self.assertRaises(PermissionError):fn(arg)

    def test_no_float_certificate(self):
        with self.assertRaises(TypeError):flatten(dict(uncertified=.1))

if __name__=='__main__':unittest.main()
