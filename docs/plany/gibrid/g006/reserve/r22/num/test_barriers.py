"""Additional mandatory mutation and exact-reproduction checks."""
import copy,unittest,hashlib
from fractions import Fraction as F
from numeric import *
from models import training,prediction,coarse
from provenance import freeze_objects,compare
from rank import build,verify
from archive import NAMES
from test_num import inputs,rows

class Barriers(unittest.TestCase):
    def sample(self):
        return dict(branch='SYNTHETIC',source_block='old',s='2015-01-01',v='2015-02-01',
                    received='2015-02-02',block_cut='2015-01-01',block_stop='2015-04-01',
                    valid=True,T_ready=True,ticker='AFLT',target_idx=0)
    def test_training_repetitions_preserved(self):
        r=self.sample();out=training([r,r],'2015-04-01');self.assertEqual(out['n'],2);self.assertEqual(out['distinct'],1)
    def test_training_permutation(self):
        a=self.sample();b=dict(a,target_idx=1,s='2015-01-02')
        x=training([a,b],'2015-04-01');y=training([b,a],'2015-04-01')
        self.assertEqual(x['common_keys_sha256'],y['common_keys_sha256'])
        self.assertNotEqual(x['original_order_sha256'],y['original_order_sha256'])
    def test_future_receipt(self):
        with self.assertRaises(AssertionError):training([dict(self.sample(),received='2015-04-02')],'2015-04-01')
    def test_receipt_equal_cut(self):
        x=training([dict(self.sample(),received='2015-04-01')],'2015-04-01');self.assertEqual(x['n'],1)
    def test_target_equal_cut(self):
        with self.assertRaises(AssertionError):training([dict(self.sample(),v='2015-04-01',block_stop='2015-07-01')],'2015-04-01')
    def test_T_not_ready(self):
        with self.assertRaises(AssertionError):training([dict(self.sample(),T_ready=False)],'2015-04-01',True)
    def test_coarse_cold_exact_B(self):
        x,fit=coarse(rows(1));b=.0023
        p=prediction(b,rows(1)[0]['phi'],fit)
        self.assertEqual(enclosure(p),exact(F.from_float(b)))
        self.assertEqual(rn_proof(enclosure(p),b)['saved'],b.hex())
    def test_sha_reproduced(self):
        sha=digest({'synthetic':1});key=['a','b'];lock=freeze_objects([(key,sha)])
        row=dict(key=key,old_sha256=sha,reproduced_sha256=sha,status='REPRODUCED_SYNTHETIC')
        self.assertTrue(compare(lock,[row]))
    def test_sha_mutation(self):
        sha=digest(1);lock=freeze_objects([(['a'],sha)])
        with self.assertRaises(AssertionError):compare(lock,[dict(key=['a'],old_sha256=sha,reproduced_sha256=digest(2),status='REPRODUCED_SYNTHETIC')])
    def test_missing_object(self):
        lock=freeze_objects([(['a'],digest(1))])
        with self.assertRaises(AssertionError):compare(lock,[])
    def test_unreproducible_is_not_pass(self):
        sha=digest(1);lock=freeze_objects([(['a'],sha)])
        row=dict(key=['a'],old_sha256=sha,status='OLD_OBJECT_NOT_REPRODUCIBLE',reason='not saved')
        self.assertTrue(compare(lock,[row]));self.assertNotEqual(row['status'],'REPRODUCED_SYNTHETIC')
    def test_rank_proof_mutation(self):
        B,X,m,z=inputs();p,_=build(B,X,m,NAMES)
        p['residual_coefficients'][0][0]='0/1'
        with self.assertRaises(AssertionError):verify(p,B,X,m,NAMES)
    def test_mu_precision_refinement(self):
        import math
        a=1.;b=math.nextafter(a,math.inf)
        q=(F.from_float(a)+F.from_float(b))/2+F(1,2**1000)
        enc,proof,p=certified_enclosures([real(q)],[float(q)])
        self.assertGreaterEqual(p,384)
        self.assertEqual(proof[0]['saved'],b.hex())
    def test_time_role_peer(self):self.assertEqual(validate_dates('2015-01-03','2015-01-01','2015-01-01','independent')['source_cut'],'2015-01-02')

if __name__=='__main__':unittest.main(verbosity=2)
