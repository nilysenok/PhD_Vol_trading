"""Pure synthetic acceptance tests. No historical paths or adapters."""
import copy,math,tempfile,unittest
from pathlib import Path
from fractions import Fraction as F
from numeric import *
from rank import build,verify,log_zero
from models import coarse,loading,training
from certificates import export,witness,geometry,balance
from archive import day,Archive,verify_archive,verify_reference,FILES,NAMES
HERE=Path(__file__).resolve().parent

def inputs():
    B=[.002+i*.00013 for i in range(17)]
    X=[.0017+i*.00017+(i%3)*.00007 for i in range(17)]
    mu=[.0021+i*.00011+(i%4)*.00003 for i in range(17)]
    z=[F((i*7)%17,17) for i in range(17)]
    return B,X,mu,z

def rows(n=24):
    return [{'target':i,'phi':[real(1)]+[real(F((i+j)%11,11)) for j in range(6)],
             'q':F(11+i%3,10),'S':F(i%5,7),'M':F(i%7,9),'F':F(i%11,13),
             'Y':.002+i*.00001,'mu_old':.002} for i in range(n)]

class Numbers(unittest.TestCase):
    def test_exact_zero(self):self.assertEqual(exact(0),{'lo':'0/1','hi':'0/1'})
    def test_interval_log(self):
        x=enclosure(__import__('real').log(real(2)));self.assertLess(parse(x)[0],F(7,10))
    def test_fraction_noncanonical(self):
        with self.assertRaises(AssertionError):parse({'lo':'0/2','hi':'0/1'})
    def test_reversed(self):
        with self.assertRaises(AssertionError):parse({'lo':'1/1','hi':'0/1'})
    def test_nan(self):
        with self.assertRaises(ValueError):canonical({'x':float('nan')})
    def test_rn_even(self):
        a=1.;b=math.nextafter(a,math.inf);q=(F.from_float(a)+F.from_float(b))/2
        p=rn_proof(exact(q),float(q));self.assertEqual(p['saved'],a.hex());self.assertEqual(p['method'],'rational_tie_even')
    def test_rn_uncertain(self):
        with self.assertRaises(NumericalStop):rn_proof({'lo':'1/1','hi':'2/1'},1.)
    def test_wrong_saved(self):
        with self.assertRaises(NumericalStop):rn_proof(exact(1),2.)
    def test_time_weekend(self):self.assertEqual(validate_dates('2015-01-03','2015-01-01','2015-01-02','author')['fit_cut'],'2015-01-01')
    def test_time_mutation(self):
        with self.assertRaises(AssertionError):validate_dates('2015-01-03','2015-01-01','2014-12-31','author')
    def test_fit_future(self):
        with self.assertRaises(AssertionError):validate_dates('2015-01-03','2015-01-04','2015-01-02','author')

class Ranks(unittest.TestCase):
    def test_gcd_dependency(self):self.assertTrue(log_zero([F(12),F(18),F(8)],[2,-1,-1])[0])
    def test_gcd_nonzero(self):self.assertFalse(log_zero([F(12),F(18)],[1,-1])[0])
    def test_empty(self):
        B,X,m,z=inputs();p,_=build(B,B,m,NAMES);self.assertEqual(p['proof_status'],'empty')
    def test_dependency(self):
        B=[.002]*17;X=[.004]*17;m=[.003]*17
        p,_=build(B,X,m,NAMES);self.assertEqual((p['rank'],p['proof_status']),(1,'exact_dependency'))
    def test_positive(self):
        B,X,m,z=inputs();p,_=build(B,X,m,NAMES);self.assertEqual(p['rank'],5)
    def test_bad_witness(self):
        B,X,m,z=inputs();p,_=build(B,X,m,NAMES);p['rank']=4
        with self.assertRaises(AssertionError):verify(p,B,X,m,NAMES)

class Models(unittest.TestCase):
    def test_cold(self):
        x,_=coarse(rows(5));self.assertIsNone(x['M']);self.assertTrue(x['cold'])
    def test_coarse_constant_coordinate(self):
        x,_=coarse(rows());self.assertEqual(x['beta'][0],exact(0));self.assertEqual(x['center'][0],exact(1))
    def test_loading_empty(self):
        x,b=loading([],'S');self.assertEqual(x['effective_beta'],exact(0));self.assertIsNone(x['beta'])
    def test_loading_insufficient(self):
        x,b=loading(rows(3),'S');self.assertFalse(x['ready']);self.assertIsNotNone(x['beta'])
    def test_loading_constant(self):
        r=rows()
        for x in r:x['S']=1
        x,b=loading(r,'S');self.assertEqual(x['beta'],exact(0))
    def test_empty_training(self):self.assertEqual(training([],'2015-04-01')['common_keys_sha256'],hashlib.sha256(b'').hexdigest())
    def test_training_future(self):
        row=dict(branch='SYNTHETIC',source_block='2015Q1',s='2015-01-01',v='2015-04-01',received='2015-04-02',block_cut='2015-01-01',block_stop='2015-04-01',valid=True,ticker='AFLT',target_idx=1)
        with self.assertRaises(AssertionError):training([row],'2015-04-01')

class Certificates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.B,cls.X,cls.m,cls.z=inputs()
        cls.cert,cls.proof,cls.delta,cls.legacy=export(cls.B,cls.X,cls.m,cls.z,'D',NAMES,['SYNTHETIC','q','2015-04-01'])
    def test_certificate_rank(self):self.assertEqual(self.cert['rank'],5)
    def test_balance(self):self.assertTrue(all(upper_pass(v['ratio']) for v in self.cert['saved']))
    def test_complement_exact(self):
        for a,b,v in zip(self.cert['pi_saved'],self.cert['complement_saved'],self.cert['sum_complements_minus_one']):
            self.assertEqual(parse(v)[0],F.from_float(float.fromhex(a))+F.from_float(float.fromhex(b))-1)
    def test_rotation(self):
        c,p,d,l=export(self.B,self.X,self.m,self.z,'DC',NAMES,['SYNTHETIC','q','2015-04-01'])
        self.assertEqual(c['z_effective'][0],enclosure(self.z[-1],c['precision']))
    def test_rotated_mutation(self):
        c=copy.deepcopy(self.cert);c['proof_ref']['sha256']='0'*64
        daily={'branch':'SYNTHETIC','block':'q','s':'2015-04-01','proofs':{digest(self.proof):self.proof}}
        with self.assertRaises(KeyError):verify_reference(daily,c)
    def test_wrong_day_reference(self):
        daily={'branch':'SYNTHETIC','block':'bad','s':'2015-04-01','proofs':{digest(self.proof):self.proof}}
        with self.assertRaises(AssertionError):verify_reference(daily,self.cert)
    def test_cold_geometry(self):self.assertIsNone(geometry(None,None,False)['zero_D'])
    def test_zero_geometry(self):
        z=[mp.iv.mpf(0)]*17;g=geometry(z,z);self.assertIsNone(g['cosine']);self.assertEqual(g['zero_D'],17)
    def test_empty_certificate(self):
        c,p,d,l=export(self.B,self.B,self.m,self.z,'D',NAMES,['SYNTHETIC','q','2015-04-01'])
        self.assertEqual(c['pi_saved'],[.5.hex()]*17)
    def test_constant_signal(self):
        c,p,d,l=export(self.B,self.X,self.m,[F(1,2)]*17,'D',NAMES,['SYNTHETIC','q','2015-04-01'])
        self.assertTrue(all(parse(x)==[0,0] for x in c['delta_ideal']))
    def test_out_of_bounds_signal(self):
        with self.assertRaises(ValueError):export(self.B,self.X,self.m,[2]*17,'D',NAMES,['SYNTHETIC','q','2015-04-01'])

class Storage(unittest.TestCase):
    def test_synthetic_guard(self):
        with self.assertRaises(AssertionError):Archive(HERE/'history_forbidden',{})
    def test_branch_guard(self):
        B,X,m,z=inputs()
        with self.assertRaises(AssertionError):day('E2016','q','2015-01-01','2015-01-01',B,X,m,{},'2014-12-31',dict(D=False,U=False,S=False))
    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path=Path(tmp)/'SYNTHETIC_EMPTY';a=Archive(path,{k:[] for k in FILES});a.seal();verify_archive(path)
            (path/'models.jsonl.gz').write_bytes(b'changed')
            with self.assertRaises(AssertionError):verify_archive(path)
    def test_key_tamper(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            a=Archive(Path(tmp)/'SYNTHETIC_KEYS',{k:[] for k in FILES})
            try:
                with self.assertRaises(AssertionError):a.write('daily',['bad'],{})
            finally:a.seal()

if __name__=='__main__':unittest.main(verbosity=2)
