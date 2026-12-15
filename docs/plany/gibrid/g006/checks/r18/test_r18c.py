import unittest,math
from copy import deepcopy
from check_r18c import expected,verify,check_sha


def rows(a='0.1',b='0.2'):
    return[dict(branch='E2016',block='2015Q1',h='22',ticker='AFLT',s='2015-01-22',ready_T='True',ready_meta='False',z=a,z_next=b,next_equal='',next_equal_na_reason='cold_n_lt22',mu_R='0.1')]

class OverlayTests(unittest.TestCase):
    def test_equal_and_unequal(self):
        for a,b,e in [('0.1','0.1','True'),('0.1','0.2','False')]:self.assertEqual(expected(rows(a,b),1)[0]['next_equal'],e)
    def test_neighbor_binary64(self):self.assertEqual(expected(rows('1',repr(math.nextafter(1.,math.inf))),1)[0]['next_equal'],'False')
    def test_signed_zero(self):self.assertEqual(expected(rows('0.0','-0.0'),1)[0]['next_equal'],'True')
    def test_roundtrip(self):
        x=math.nextafter(.1,math.inf);s=format(x,'.17g');self.assertEqual(expected(rows(s,repr(x)),1)[0]['next_equal'],'True')
    def test_nonfinite(self):
        for x in ('nan','inf','-inf'):
            with self.assertRaises(ValueError):expected(rows(x,'1'),1)
    def test_missing_z(self):
        with self.assertRaises(ValueError):expected(rows('','1'),1)
    def test_wrong_readiness(self):
        a=rows();a[0]['ready_T']='False'
        with self.assertRaises(ValueError):expected(a,1)
    def test_wrong_reason(self):
        a=rows();a[0]['next_equal_na_reason']='other'
        with self.assertRaises(ValueError):expected(a,1)
    def test_duplicate_source_key(self):
        a=rows();a+=deepcopy(a)
        with self.assertRaises(ValueError):expected(a,2)
    def test_wrong_source_row(self):
        a=rows();b=expected(a,1);b[0]['source_row']='1'
        with self.assertRaises(AssertionError):verify(a,b,1)
    def test_wrong_overlay_key(self):
        a=rows();b=expected(a,1);b[0]['ticker']='VTBR'
        with self.assertRaises(AssertionError):verify(a,b,1)
    def test_full_view_unchanged(self):
        a=rows();b=expected(a,1);old=deepcopy(a);self.assertEqual(verify(a,b,1)['changed_cells'],2);self.assertEqual(old,a)
    def test_wrong_sha(self):
        with self.assertRaises(AssertionError):check_sha('a','b')
    def test_no_out_C_without_permission(self):
        import check_r18c
        from unittest.mock import patch
        with patch('check_r18c.Path.exists',return_value=False):
            with self.assertRaises(PermissionError):check_r18c.run()

if __name__=='__main__':unittest.main()
