import json,unittest
from fractions import Fraction as Q
from reuse import above,internal_decision
from storage import encoded
from ledger import score
from test_accounting import sample

class ReuseTests(unittest.TestCase):
    def test_intervals_not_display(self):
        x=dict(lo='2/100',hi='3/100',value=-100.,sign=1)
        self.assertTrue(above(x,Q(1,100)))
        self.assertFalse(above(dict(lo='1/100',hi='1/100',value=100.,sign=1),Q(1,100)))
        with self.assertRaises(ArithmeticError):above(dict(lo='0',hi='1',value=1.,sign=1),Q(1,2))
    def test_decision_replay(self):
        rows,models=sample();ledger,decision,_=score(rows,rows,models,False)
        sealed=json.loads(json.dumps(ledger,default=encoded))
        self.assertEqual(internal_decision(sealed,rows,models),decision)

if __name__=='__main__':unittest.main()
