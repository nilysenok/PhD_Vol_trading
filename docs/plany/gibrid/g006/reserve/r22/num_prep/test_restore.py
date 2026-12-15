"""Pure artificial restoration/tamper tests, no own S output access."""
import unittest,sys,copy
from restore import NUM,recipe,restore,check_num
from safeio import canonical,sha
sys.path.insert(0,str(NUM))
from test_num import inputs
from certificates import witness
from archive import NAMES

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        B,X,m,z=inputs();p,_=witness(B,X,m,NAMES)
        cls.signed=recipe(B,X,m,NAMES,96,p,['SYNTHETIC','NEW_A','2015-04-01'])
    def test_exact_restore(self):self.assertEqual(sha(canonical(restore(self.signed))),self.signed['recipe']['proof_sha256'])
    def test_recipe_sha(self):
        r=copy.deepcopy(self.signed);r['recipe']['B'][0]=float(.5).hex()
        with self.assertRaises(AssertionError):restore(r)
    def test_resigned_input(self):
        r=copy.deepcopy(self.signed);r['recipe']['B'][0]=float(.5).hex();r['recipe_sha256']=sha(canonical(r['recipe']))
        with self.assertRaises(AssertionError):restore(r)
    def test_wrong_code(self):
        r=copy.deepcopy(self.signed);r['recipe']['num_code_sha256']='0'*64;r['recipe_sha256']=sha(canonical(r['recipe']))
        with self.assertRaises(AssertionError):restore(r)
    def test_wrong_name_order(self):
        r=copy.deepcopy(self.signed);r['recipe']['names'].reverse();r['recipe_sha256']=sha(canonical(r['recipe']))
        with self.assertRaises(AssertionError):restore(r)
    def test_wrong_day_role(self):
        r=copy.deepcopy(self.signed);r['recipe']['day_key'][0]='E2016';r['recipe_sha256']=sha(canonical(r['recipe']))
        with self.assertRaises(AssertionError):restore(r)
if __name__=='__main__':unittest.main(verbosity=2)
