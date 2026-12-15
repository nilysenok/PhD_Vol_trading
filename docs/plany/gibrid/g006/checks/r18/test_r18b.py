import unittest
from copy import deepcopy
from check_r18b import expected,verify,check_sha,METRICS


def fixture(ledger=False):
    rows=[]
    for branch,block in [('E2016','2015Q1'),('E2018','2015Q1'),('E2018','2016')]:
        r=dict(branch=branch,block=block,h='22',reason='missing_feature_name',n='',zero_residual='',unrelated='keep')
        if ledger:r.update(kind='feature_diag',rule='z_hat/z_bar',ticker='ALL',estimate='none')
        for m in METRICS:
            for s in ('','_lo','_hi','_status','_reason'):r[m+s]=''
        if block=='2016':r.update(reason='',n='17',zero_residual='2',mse_pred='0.1',mse_pred_status='interval')
        rows.append(r)
    return rows

class CorrectionTests(unittest.TestCase):
    def test_exact_two_rows_28cells_warm_preserved(self):
        for ledger in (False,True):
            a=fixture(ledger);b,c=expected(a,ledger);self.assertEqual(len(c),28);self.assertEqual(a[-1],b[-1]);self.assertEqual(verify(a,b,ledger),dict(changed_rows=2,changed_cells=28))
    def test_duplicate_key_stop(self):
        a=fixture();a.append(deepcopy(a[0]))
        with self.assertRaises(ValueError):expected(a)
    def test_nonempty_status_stop(self):
        a=fixture();a[0]['gain_status']='NA'
        with self.assertRaises(ValueError):expected(a)
    def test_nonempty_counter_stop(self):
        a=fixture();a[0]['n']='0'
        with self.assertRaises(ValueError):expected(a)
    def test_wrong_reason_stop(self):
        a=fixture();a[0]['reason']='cold'
        with self.assertRaises(ValueError):expected(a)
    def test_missing_target_stop(self):
        with self.assertRaises(ValueError):expected(fixture()[1:])
    def test_unrelated_change_stop(self):
        a=fixture();b,_=expected(a);b[0]['unrelated']='bad'
        with self.assertRaises(AssertionError):verify(a,b)
    def test_order_change_stop(self):
        a=fixture();b,_=expected(a);b.reverse()
        with self.assertRaises(AssertionError):verify(a,b)
    def test_wrong_sha_stop(self):
        with self.assertRaises(AssertionError):check_sha('x','y')
    def test_no_out_B_access_without_new_signal(self):
        import check_r18b
        from unittest.mock import patch
        with patch('check_r18b.Path.exists',return_value=False):
            with self.assertRaises(PermissionError):check_r18b.run()

if __name__=='__main__':unittest.main()
