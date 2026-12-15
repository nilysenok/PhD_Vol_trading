"""Synthetic checks of shared proof identity and missing provenance."""
import copy,unittest
from numeric import digest
from certificates import witness
from archive import verify_reference,NAMES
from test_num import inputs

class References(unittest.TestCase):
    def fixture(self):
        B,X,m,z=inputs();p,_=witness(B,X,m,NAMES)
        key=['SYNTHETIC','q','2015-04-01'];sha=digest(p)
        old=dict(branch=key[0],block=key[1],s=key[2],proofs={sha:p})
        query=dict(branch='SYNTHETIC',block='q',s='2015-04-02',proofs={},
                   B=[x.hex() for x in B],X=[x.hex() for x in X],mu_saved=[x.hex() for x in m])
        cert=dict(proof_ref=dict(day_key=key,sha256=sha),rank=p['rank'],active_indices=p['active_indices'])
        return old,query,cert
    def test_cross_day(self):
        old,q,c=self.fixture();self.assertEqual(verify_reference(q,c,{('SYNTHETIC','q','2015-04-01'):old})['rank'],5)
    def test_cross_day_wrong_A(self):
        old,q,c=self.fixture();q['mu_saved'][0]=float(.5).hex()
        with self.assertRaises(AssertionError):verify_reference(q,c,{('SYNTHETIC','q','2015-04-01'):old})
    def test_missing_day_whitelist(self):
        old,q,c=self.fixture()
        with self.assertRaises(AssertionError):verify_reference(q,c)
    def test_changed_proof(self):
        old,q,c=self.fixture();sha=c['proof_ref']['sha256'];old['proofs'][sha]['rank']=4
        with self.assertRaises(AssertionError):verify_reference(q,c,{('SYNTHETIC','q','2015-04-01'):old})

if __name__=='__main__':unittest.main(verbosity=2)
