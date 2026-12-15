import unittest
from fractions import Fraction as Q
from compare_util import issues,format_notes,near,scalar

class ComparisonTests(unittest.TestCase):
    def setUp(self):issues.clear();format_notes.clear()
    def test_rational_text(self):
        near('1/3','0.333333333333333333333333',('synthetic',),'x')
        self.assertFalse(issues)
    def test_K569_separate_from_last_decimal(self):
        text='0.'+'9'*80
        row=dict(x=text,x_lo='1',x_hi='1')
        scalar(Q(1),row,'x',('synthetic',))
        self.assertFalse(issues);self.assertEqual(len(format_notes),1)
    def test_sign_is_not_relaxed_by_tolerance(self):
        row=dict(x='-1e-30',x_lo='-1e-30',x_hi='-1e-30')
        scalar(Q(1,10**30),row,'x',('synthetic',))
        self.assertTrue(any(r['kind']=='strict_sign'for r in issues))
    def test_interval_mismatch_remains_failure(self):
        row=dict(x='1',x_lo='1.1',x_hi='1.2')
        scalar(Q(1),row,'x',('synthetic',))
        self.assertTrue(any(r['kind']=='interval_distance'for r in issues))

if __name__=='__main__':unittest.main()
