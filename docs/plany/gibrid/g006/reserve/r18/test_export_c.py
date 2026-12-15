"""Synthetic only: exact observed RN64 equality and a unique overlay."""
import math,unittest,copy
from types import SimpleNamespace
from export_c import equality,build,verify_join,check_sha


def rows():
    base=dict(branch='E2016',block='2015Q1',h='22',ticker='AFLT',s='2015-01-22',
              ready_T='True',ready_meta='False',z='0.5',z_next='0.5',
              next_equal='',next_equal_na_reason='cold_n_lt22',zhat_na_reason='cold_n_lt22')
    warm=dict(base,s='2015-01-23',ready_meta='True',next_equal='True',next_equal_na_reason='')
    return [base,warm]


class ExportCTests(unittest.TestCase):
    def test_equal(self):self.assertEqual(equality('0.5','0.5'),'True')
    def test_adjacent(self):self.assertEqual(equality('0.5',repr(math.nextafter(.5,1.))),'False')
    def test_signed_zero(self):self.assertEqual(equality('-0.0','0.0'),'True')
    def test_roundtrip(self):
        for x in [.1,math.nextafter(.1,0),math.nextafter(.1,1)]:
            self.assertEqual(equality(repr(x),repr(x)),'True')
    def test_nonfinite_missing(self):
        for x in ('nan','inf','-inf',''):
            with self.assertRaises(AssertionError):equality(x,'0.5')
    def test_overlay(self):
        r=rows();before=copy.deepcopy(r);a=build(r,1);verify_join(r,a,1)
        self.assertEqual(r,before);self.assertEqual(a[0]['next_equal'],'True')
        self.assertEqual(r[0]['zhat_na_reason'],'cold_n_lt22')
    def test_duplicate(self):
        r=rows();r.append(dict(r[0]))
        with self.assertRaises(AssertionError):build(r,1)
    def test_reason(self):
        r=rows();r[0]['next_equal_na_reason']='other'
        with self.assertRaises(AssertionError):build(r,1)
    def test_readiness(self):
        r=rows();r[0]['ready_T']='yes'
        with self.assertRaises(AssertionError):build(r,1)
    def test_row_key(self):
        r=rows();a=build(r,1);a[0]['source_row']=1
        with self.assertRaises(AssertionError):verify_join(r,a,1)
    def test_wrong_sha(self):
        with self.assertRaises(AssertionError):check_sha(SimpleNamespace(read_bytes=lambda:b'toy'),'0'*64)

if __name__=='__main__':unittest.main()
