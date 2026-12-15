"""Synthetic only: no files except this independent code are inputs."""
import unittest
from fractions import Fraction as Q
from datetime import date,timedelta
import numpy as np
from model import fit,issue,features,solve,rank,log64,dot
from numeric import binary,logarithm,difference
from timeline import training,blocks,evaluate_mask,query_fit,NAMES
from source import require_permit


def history(n=30,constant=False,linear=False):
    out=[]
    for i in range(n):
        s=str(date(2015,1,1)+timedelta(days=i))
        B=1+(i%7)/8;XP=B*(1+(i%3)/4)
        T=XP if constant else XP*(1+(i%5)/8)
        out.append(dict(branch='E2016',ticker='AFLT',s=s,tp=str(date(2015,1,1)+timedelta(days=i+1)),
                        real=True,ready_T=True,B=B,XP=XP,T=T,Y=B*(.3+(i%9)/4)))
    return out

def query(B=1.,XP=2.,T=3.,ready=True):return dict(ticker='AFLT',s='2015-04-01',B=B,XP=XP,T=T,ready_T=ready)


class ModelTests(unittest.TestCase):
    def test_exact_system(self):
        A=[[Q(3),Q(1)],[Q(1),Q(2)]];b=[Q(9),Q(8)];x=solve(A,b)
        self.assertEqual([dot(r,x)for r in A],b)
    def test_rank(self):
        self.assertEqual(rank([[0,0],[0,0]]),0)
        self.assertEqual(rank([[1,2],[2,4]]),1)
        self.assertEqual(rank([[1,2],[2,4+Q(1,10**70)]]),2)
    def test_log_rounding(self):
        for q in (Q(1),Q(2),Q(1,10**50),Q(2**53+1,2**53)):
            r=log64(q);lo,hi=logarithm(q,200)
            self.assertEqual(float(r),float(lo));self.assertEqual(float(r),float(hi))
    def test_22_vs_21(self):
        self.assertFalse(fit(history(21)).ready);self.assertTrue(fit(history(22)).ready)
    def test_dates_not_rows(self):
        h=history(21);h.append(dict(h[-1]));self.assertFalse(fit(h).ready)
    def test_cold(self):
        a=issue(fit([]),query());self.assertEqual(a['mu'],[1.]*3)
        self.assertEqual(a['S'],[1.]*3);self.assertEqual(a['C'],[1.]*3)
    def test_constant_b(self):
        f=fit(history(constant=True));self.assertEqual(f.varb,0)
        a=issue(f,query(T=9));self.assertEqual(len(set(a['mu'])),1)
    def test_missing_current_teacher(self):
        f=fit(history());a=issue(f,query(ready=False));self.assertEqual(len(set(a['mu'])),1)
    def test_true_zero_not_missing(self):
        f=fit(history());a=issue(f,query(T=2.));self.assertEqual(a['b'],0)
        self.assertEqual(a['varb'],f.varb);self.assertTrue(a['ready_meta'])
    def test_identity_before_clip(self):
        f=fit(history());a=issue(f,query());self.assertEqual(a['z'][1]-a['z'][2],f.beta1[2]*a['eta'])
    def test_no_future_queries(self):
        f=fit(history())
        for key in ('Y','tp','real','has_session'):
            with self.assertRaises(ValueError):issue(f,dict(query(),**{key:0}))
    def test_source_denied(self):
        from unittest.mock import patch
        with patch('source.Path.exists',return_value=False):
            with self.assertRaises(PermissionError):require_permit()
    def test_numpy_ridge_reference(self):
        h=history();f=fit(h);v=np.array([list(map(float,features(r['B'],r['XP'],r['T'],f.C)))for r in h])
        y=np.array([r['Y']/r['B']for r in h]);X=v-v.mean(0)
        G=np.einsum('ni,nj->ij',X,X)+22*np.eye(3)
        rhs=np.einsum('ni,n->i',X,y-y.mean())
        np.testing.assert_allclose(list(map(float,f.beta1)),np.linalg.solve(G,rhs),rtol=1e-13,atol=1e-14)
    def test_ols_orthogonal(self):
        h=history();f=fit(h);v=[features(r['B'],r['XP'],r['T'],f.C)for r in h]
        e=[r[2]-f.avg[2]-dot([r[j]-f.avg[j]for j in range(2)],f.gamma)for r in v]
        self.assertEqual(sum(e),0)
        for j in range(2):self.assertEqual(sum((r[j]-f.avg[j])*z for r,z in zip(v,e)),0)
    def test_scale_invariance(self):
        h=history();f=fit(h);a=issue(f,query())
        hs=[dict(r,**{k:r[k]*8 for k in ('B','XP','T','Y')})for r in h]
        fs=fit(hs);b=issue(fs,query(B=8,XP=16,T=24))
        self.assertEqual(f.beta1,fs.beta1);self.assertEqual(a['codes'],b['codes'])
        self.assertEqual([m*8 for m in a['mu']],b['mu'])
    def test_B_equals_XP(self):
        f=fit(history());a=issue(f,query(XP=1,T=2))
        self.assertEqual(a['codes'],['B']*3);self.assertEqual(a['S'],[1.]*3)
    def test_negative_mu_no_floor(self):
        from dataclasses import replace
        f=fit(history());f=replace(f,yc=Q(-100),beta0=(Q(0),)*2,beta1=(Q(0),)*3)
        a=issue(f,query());self.assertEqual(a['mu'],[0.]*3)
        self.assertEqual(a['C'],[1.]*3)
    def test_upper_clip(self):
        from dataclasses import replace
        f=fit(history());f=replace(f,yc=Q(100),beta0=(Q(0),)*2,beta1=(Q(0),)*3)
        a=issue(f,query());self.assertEqual(a['C'],[2.]*3)
    def test_different_mu_same_action(self):
        self.assertEqual(difference(Q(10),Q(2),Q(1)).sign(),1)
        self.assertEqual(difference(Q(11),Q(2),Q(1)).sign(),1)
    def test_wrong_expensive_switch(self):
        self.assertEqual(difference(Q(1),Q(2),Q(1)).sign(),-1)
    def test_fit_permutation(self):
        a=fit(history());b=fit(history()[::-1]);self.assertEqual(a,b)
    def test_tp_strict_left(self):
        h=history();cut=h[-1]['tp'];r=training(h,cut,'AFLT','E2016')
        self.assertNotIn(h[-1],r);self.assertTrue(all(x['tp']<cut for x in r))
    def test_mutated_future_no_change(self):
        h=history();cut=h[23]['tp'];a=fit(training(h,cut,'AFLT','E2016'))
        m=[dict(r,Y=1e90,T=99.)if r['tp']>=cut else r for r in h]
        b=fit(training(m,cut,'AFLT','E2016'));self.assertEqual(a,b)
    def test_physical_prefix(self):
        h=history();cut=h[23]['tp'];a=training(h,cut,'AFLT','E2016')
        b=training([r for r in h if r['tp']<cut],cut,'AFLT','E2016');self.assertEqual(a,b)
    def test_duplicate_archive(self):
        h=history();h.append(dict(h[0]))
        with self.assertRaises(ValueError):training(h,'2015-04-01','AFLT','E2016')
    def test_irregular_clock_and_zero(self):
        from timeline import target
        ds=['2015-01-01','2015-01-03','2015-02-01','2015-03-01'];ys=[1,0,2,3]
        self.assertEqual(target(ds,ys,ds[0],2),('2015-02-01',2))
    def test_quarter_training_and_break(self):
        h=history();h[0]['tp']='2015-04-01';h[1]['ticker']='IRAO';h[1]['tp']='2015-01-20'
        self.assertNotIn(h[0],training(h,'2015-07-01','AFLT','E2016'))
        self.assertEqual(training(h,'2015-07-01','IRAO','E2016'),[])
    def test_eval_includes_break(self):
        r=dict(real=True,s='2015-01-01',tp='2015-01-20',Y=1)
        self.assertTrue(evaluate_mask(r,'2015-01-01','2015-04-01'))
    def test_branch_blocks(self):
        self.assertEqual(len(blocks(2016)),5);self.assertEqual(len(blocks(2018)),13)
        self.assertEqual(blocks(2016)[-1],('2016','2016-01-01','2017-01-01'))

if __name__=='__main__':unittest.main()
