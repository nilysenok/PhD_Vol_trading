import unittest
from unittest.mock import patch
from fractions import Fraction as Q
from dataclasses import replace
from datetime import date,timedelta
import math
from composition import snapshot,NAMES
from model import fit,issue
from math18 import total,dot,rank,solve
from timeline import history,fit_history,blocks,prepare_barrier
from source18 import permit
from registry import keys,attempt,repeat


def raw():
    return {n:[dict(date='2015-04-01',rv=1.,jump=i/32),dict(date='2015-04-02',rv=2.,jump=i/32)]for i,n in enumerate(NAMES)}
def rows(n=30,constant_b=False,constant_z=False):
    out=[]
    for i in range(n):
        s=str(date(2015,1,1)+timedelta(days=i));tp=str(date(2015,1,2)+timedelta(days=i))
        B=1+(i%7)/8;XP=B*(1+(i%3)/4);T=XP if constant_b else XP*(1+(i%5)/8)
        z=0. if constant_z else(i%5-2)/4
        out.append(dict(branch='E2016',source_block='2015Q1',ticker='AFLT',s=s,tp=tp,B=B,XP=XP,T=T,Y=B*(1+z/2+(i%3)/8),z=z,ready_T=True,real=True))
    return out

def query(ready=True):return dict(B=1.,XP=2.,T=3.,ready_T=ready,z=.5,z_next=-.25)

class CompositionTests(unittest.TestCase):
    def test_exact_center(self):
        a=snapshot(raw(),'2015-04-03','2015-04-01');self.assertTrue(a['ready_T'])
        self.assertEqual(a['raw_sum'],0);self.assertEqual(a['rounded_sum'],a['round_error_sum'])
    def test_equal_rv_different_j(self):
        a=raw();b=raw();b[NAMES[0]][-1]['jump']=1.
        self.assertEqual(a[NAMES[0]][-1]['rv'],b[NAMES[0]][-1]['rv'])
        self.assertNotEqual(snapshot(a,'2015-04-03','2015-04-01')['z'],snapshot(b,'2015-04-03','2015-04-01')['z'])
    def test_zero_jump(self):
        a=raw()
        for rr in a.values():
            for r in rr:r['jump']=0.
        self.assertEqual(set(snapshot(a,'2015-04-03','2015-04-01')['z'].values()),{0.})
    def test_zero_rv_not_zero_feature(self):
        a=raw();a[NAMES[0]][-1]['rv']=0.
        b=snapshot(a,'2015-04-03','2015-04-01');self.assertFalse(b['ready_T']);self.assertIsNone(b['z'])
    def test_impossible_and_missing_jump_stop(self):
        for value in (3.,-1.,float('nan'),None):
            a=raw()
            if value is None:del a[NAMES[0]][-1]['jump']
            else:a[NAMES[0]][-1]['jump']=value
            with self.assertRaises((ValueError,TypeError)):snapshot(a,'2015-04-03','2015-04-01')
    def test_not_searching_old_common_date(self):
        a=raw();a[NAMES[0]].pop();b=snapshot(a,'2015-04-03','2015-04-01')
        self.assertFalse(b['ready_T']);self.assertIsNone(b['d'])
    def test_ignore_current_and_future_jump(self):
        a=raw();ref=snapshot(a,'2015-04-03','2015-04-01')
        for rr in a.values():rr.extend([dict(date='2015-04-03',rv=0,jump=float('nan'),ready_T=False),dict(date='2015-04-05',rv=-1,jump=-5,ready_T=True)])
        self.assertEqual(ref,snapshot(a,'2015-04-03','2015-04-01'))
    def test_physical_break_future_J_and_readiness(self):
        a=raw()
        for rr in a.values():rr.append(dict(date='2015-04-04',rv=0,jump=None,ready_T=True))
        cut={n:[r for r in rr if r['date']<'2015-04-03']for n,rr in a.items()}
        self.assertEqual(snapshot(a,'2015-04-03','2015-04-01'),snapshot(cut,'2015-04-03','2015-04-01'))
    def test_future_ready_mutation_does_not_open_old_J(self):
        a=raw();a[NAMES[0]].append(dict(date='2015-04-05',rv=1,jump=999,ready_T=False))
        x=snapshot(a,'2015-04-03','2015-04-01');a[NAMES[0]][-1]['ready_T']=True
        self.assertEqual(x,snapshot(a,'2015-04-03','2015-04-01'))
    def test_params_cold_ignores_J(self):
        a=raw();a[NAMES[0]][-1]['jump']=float('nan')
        self.assertIsNone(snapshot(a,'2015-04-03','2015-04-01',False)['z'])
    def test_irregular_clock_and_break(self):
        a=raw()
        for rr in a.values():rr[0]['date']='2015-01-18';rr[1]['date']='2015-01-20'
        self.assertFalse(snapshot(a,'2015-01-21','2015-01-01')['ready_T'])
    def test_permutation_and_scale(self):
        a=raw();x=snapshot(a,'2015-04-03','2015-04-01')
        b={n:[dict(r,rv=r['rv']*8,jump=r['jump']*8)for r in a[n]]for n in reversed(NAMES)}
        self.assertEqual(x['z'],snapshot(b,'2015-04-03','2015-04-01')['z'])
    def test_sender_keeps_recipient_mass(self):
        a=raw();before=snapshot(a,'2015-04-03','2015-04-01');a[NAMES[0]][-1]['jump']+=.5
        after=snapshot(a,'2015-04-03','2015-04-01')
        self.assertAlmostEqual(after['z_next'][NAMES[0]]-before['z_next'][NAMES[0]],-.25/16)

class ModelTests(unittest.TestCase):
    def test_empty_and_21(self):
        for n in (0,21):
            f=fit(rows(n));self.assertFalse(f.ready);self.assertIsNone(f.varz);self.assertIsNone(f.C)
            self.assertEqual(issue(f,query())['mu'],[1.]*4)
    def test_22(self):self.assertTrue(fit(rows(22)).ready)
    def test_constant_z(self):
        f=fit(rows(constant_z=True));a=issue(f,query());self.assertEqual(f.varz,0)
        self.assertEqual(f.betaJ[:3],f.betaR);self.assertEqual(len(set(a['mu'])),1)
        self.assertFalse(a['active']);self.assertFalse(a['identity_checked']);self.assertIsNotNone(a['eta'])
    def test_constant_b_variable_z(self):
        f=fit(rows(constant_b=True));self.assertEqual(f.varb,0);self.assertEqual(f.betaJ[2],0)
        self.assertNotEqual(f.betaJ[3],0);self.assertTrue(issue(f,query())['active'])
    def test_both_identities(self):
        f=fit(rows());a=issue(f,query());h=a['h']
        self.assertEqual(h[1]-h[2],f.betaJ[3]*a['eta'])
        self.assertEqual(h[1]-h[3],f.betaJ[3]*(a['z']-a['z_next']))
    def test_notready_NA_and_beta0_return(self):
        f=fit(rows());a=issue(f,query(False))
        self.assertIsNone(a['z']);self.assertIsNone(a['zhat']);self.assertIsNone(a['eta_zero'])
        self.assertFalse(a['identity_checked']);self.assertEqual(len(set(a['mu'])),1)
    def test_cold_has_real_z(self):
        a=issue(fit([]),query());self.assertEqual(a['z'],Q(1,2));self.assertIsNone(a['zhat'])
    def test_zero_beta_not_unavailable(self):
        f=fit(rows());f=replace(f,betaJ=(*f.betaR,Q(0)))
        a=issue(f,query());self.assertTrue(a['active']);self.assertEqual(len(set(a['mu'])),1)
    def test_same_z_next(self):
        q=query();q['z_next']=q['z'];a=issue(fit(rows()),q);self.assertEqual(a['h'][1],a['h'][3])
    def test_future_query_rejected(self):
        with self.assertRaises(ValueError):issue(fit(rows()),dict(query(),tp='2050-01-01'))
    def test_source_guard(self):
        with patch('source18.Path.exists',return_value=False):
            with self.assertRaises(PermissionError):permit()
    def test_strict_training_cut_and_future_J(self):
        a=rows();cut='2015-01-27';before=fit_history(a,cut,'AFLT','E2016')
        b=[dict(r,z=float('nan'),ready_T=False)if r['tp']>=cut else r for r in a]
        self.assertEqual(before,fit_history(b,cut,'AFLT','E2016'))
        self.assertEqual(before,fit_history([r for r in a if r['tp']<cut],cut,'AFLT','E2016'))
    def test_zero_Y_kept_and_break_excluded(self):
        a=rows();a[0]['Y']=0
        self.assertIn(a[0],history(a,'2015-04-01','AFLT','E2016'))
        b=[dict(r,ticker='IRAO',tp='2015-01-20')for r in a[:1]]
        self.assertEqual(history(b,'2015-04-01','IRAO','E2016'),[])
    def test_ranks_and_orthogonality(self):
        f=fit(rows());self.assertIn(f.ranks[-1],range(4));self.assertEqual(rank([[1,2],[2,4]]),1)
        self.assertEqual(solve([[2,1],[1,2]],[3,3]),[Q(1),Q(1)])
    def test_scale_and_reordering(self):
        a=rows();f=fit(a);b=[dict(r,**{k:r[k]*8 for k in ('B','XP','T','Y')})for r in a]
        g=fit(b);self.assertEqual(f.betaJ,g.betaJ);self.assertEqual(f,fit(list(reversed(a))))
        q=query();q.update(B=8.,XP=16.,T=24.);self.assertEqual([x*8 for x in issue(f,query())['mu']],issue(g,q)['mu'])
    def test_floor_and_clip(self):
        f=fit(rows());g=replace(f,qbar=Q(-100),beta0=(Q(0),)*2,betaR=(Q(0),)*3,betaJ=(Q(0),)*4)
        a=issue(g,query());self.assertEqual(a['mu'],[0.]*4);self.assertEqual(a['C'],[1.]*4)
        g=replace(g,qbar=Q(100));self.assertEqual(issue(g,query())['C'],[2.]*4)

class RegistryTests(unittest.TestCase):
    def test_1728(self):
        k=keys();self.assertEqual(len(k),1728);self.assertEqual(sum(map(attempt,k)),144);self.assertEqual(sum(map(repeat,k)),36)
    def test_barrier_is_joint(self):
        statuses=[]
        for b,y in [('E2016',2016),('E2018',2018)]:
            for block,c,stop in blocks(y):statuses.append(dict(branch=b,block=block,fit_all=True,Uh_rows=1,Uh_names=list(NAMES)))
        self.assertTrue(prepare_barrier(statuses)['admitted'])
        for r in statuses:
            if r['branch']=='E2018':r['Uh_rows']=0;r['Uh_names']=[]
        self.assertFalse(prepare_barrier(statuses)['admitted']);self.assertEqual(keys(False),[])

if __name__=='__main__':unittest.main()
