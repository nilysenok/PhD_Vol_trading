import unittest,sys,importlib.util
from pathlib import Path
from fractions import Fraction as Q
from dataclasses import replace
from test_core import rows,query
from model import fit,issue
from composition import NAMES
from stats18 import weighted,feature_diag
from ledger18 import block
from timeline import blocks,prepare_barrier
from registry import keys
from export18 import metric

class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).resolve().parents[1]/'r17/model.py'
        spec=importlib.util.spec_from_file_location('r17_pure_reference',path)
        cls.old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cls.old;spec.loader.exec_module(cls.old)
    def test_all_R17_fallbacks(self):
        for hh in (rows(0),rows(),rows(constant_b=True),rows(constant_z=True)):
            a,b=fit(hh),self.old.fit(hh)
            for ready in (True,False):
                q=query(ready);new=issue(a,q);old=self.old.issue(b,{k:v for k,v in q.items()if k not in ('z','z_next')})
                self.assertEqual(new['mu'][0],old['mu'][1]);self.assertEqual(new['S'][0],old['S'][1]);self.assertEqual(new['C'][0],old['C'][1])
    def test_OLS_rank0(self):
        h=rows()
        for r in h:r.update(B=1.,XP=1.,T=1.)
        self.assertEqual(fit(h).ranks[-1],0)
    def test_OLS_rank1(self):
        h=rows()
        for i,r in enumerate(h):r.update(B=1.,XP=2.**(i%3),T=2.**(i%3))
        self.assertEqual(fit(h).ranks[-1],1)
    def test_OLS_rank2(self):
        h=rows()
        for i,r in enumerate(h):r.update(B=2.**(i%3),XP=2.**(i%3+i%4),T=2.**(i%3+i%4))
        self.assertEqual(fit(h).ranks[-1],2)
    def test_OLS_rank3(self):self.assertEqual(fit(rows()).ranks[-1],3)
    def test_variance_denominator_N(self):
        h=rows();f=fit(h);values=[Q.from_float(r['z'])for r in h];bar=sum(values)/len(values)
        self.assertEqual(f.varz,sum((z-bar)**2 for z in values)/len(values))
    def test_cold_coefficients_are_NA(self):
        from coeff18 import record
        a,sha=record(fit([]));self.assertIsNone(a['C_train_num']);self.assertIsNone(a['ranks']);self.assertEqual(a['N'],0)
    def test_normal_residuals_and_shared_moments(self):
        f=fit(rows());self.assertEqual(f.normal_errors,(Q(0),)*4);self.assertEqual(len(f.moments_sha),64)
    def test_midpoint_all_artificial_signs(self):
        from numeric import Expression as E
        for x in (Q(1,3),Q(-1,7),Q(0),Q(5,16)):
            a=metric(E(x));self.assertLessEqual(Q(a['lo']),Q(a['point']));self.assertLessEqual(Q(a['point']),Q(a['hi']))

class IntegrationTests(unittest.TestCase):
    def fixture(self):
        f=fit(rows());models={n:f for n in NAMES};out=[]
        for i,n in enumerate(NAMES):
            q=query();q.update(z=(i-8)/16,z_next=(8-i)/16)
            a=issue(f,q)
            out.append(dict(ticker=n,s='2016-01-05',tp='2016-02-05',Y=1.+i/16,B=q['B'],XP=q['XP'],T=q['T'],answer=a,zbar=f.avg[3]))
        return out,models
    def test_complete_artificial1728(self):
        rr,models=self.fixture();out=[]
        for branch,y in [('E2016',2016),('E2018',2018)]:
            for name,c,stop in blocks(y):out.extend(block(rr,rr,models,branch,name,name==str(y),admitted=True))
        self.assertEqual(len(out),1728);self.assertEqual({r['key']for r in out},set(keys()))
        self.assertEqual(sum(r['attempts']for r in out),144);self.assertEqual(sum(r['repeat']for r in out),36)
    def test_no_evaluate_when_prepare_fails(self):
        rr,models=self.fixture()
        with self.assertRaises(PermissionError):block(rr,rr,models,'E2016','2016',True,False)
    def test_empty_eval_has_NA_not_renormalization(self):
        rr,models=self.fixture();out=block(rr[:-1],rr,models,'E2016','2016',True,True)
        self.assertTrue(all(r['values']['reason']=='empty_eval_name'for r in out))
    def test_feature_measure_equal_names(self):
        rr,models=self.fixture();more=[dict(rr[0])for _ in range(5)];d=feature_diag(rr+more)
        self.assertEqual(d['n'],22);self.assertEqual(d['residual_mse'],d['MSE_pred'])
    def test_status_not_beta_availability(self):
        from decision18 import decision
        rr,models=self.fixture();rr=weighted(rr)
        f=replace(next(iter(models.values())),betaJ=(*next(iter(models.values())).betaR,Q(0)))
        for r in rr:r['answer']=issue(f,dict(query(),z=.5,z_next=-.25))
        from numeric import Expression as E
        c={('S','J',x):dict(m17=E(),J=E(),eligible_gain=E(),within=E(),without_largest=E())for x in ('R','E','L')}
        m={k:dict(MSE_Y=E(1),MSE_D=E(1))for k in ('R','J','E','L')}
        self.assertEqual(decision(rr,models,c,m,True)['status'],'fail')
    def test_status_hierarchy(self):
        from decision18 import verdict
        d=[]
        for b,y in [('E2016',2016),('E2018',2018)]:
            for name,c,stop in blocks(y):d.append(dict(branch=b,block=name,status='pass'))
        self.assertEqual(verdict(d)[-1]['status'],'pass');d[0]['status']='unavailable';self.assertEqual(verdict(d)[-1]['status'],'pass')
        d[1]['status']='unavailable';self.assertEqual(verdict(d)[-1]['status'],'unavailable')

if __name__=='__main__':unittest.main()
