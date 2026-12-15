"""Only artificial names/rows; independent decomposition and complete ledger tests."""
import unittest
from fractions import Fraction as Q
from dataclasses import replace
from model import fit,issue
from numeric import Expression as E,binary,loss
from account_r17 import weights,score_level,score_contrast,mean_diagnostics,feature_diagnostics,support,decision,verdict,PAIRS
from registry import keys,attempts
from timeline import NAMES
from test_model import history,query


def sample():
    f=fit(history());rows=[]
    for i,n in enumerate(NAMES):
        a=issue(f,query())
        a.update(mu=[1.,2.,1.5],S=[1.,2. if i==0 else 1.,1.],C=[1.,1.5 if i==0 else 1.,1.],eta=Q(1),varb=Q(1),ready_meta=True)
        rows.append(dict(ticker=n,s='2016-01-01',tp='2016-02-01',Y=1.+i/4,B=1.,XP=2.,T=3.,ready_T=True,answer=a))
    return weights(rows),{n:f for n in NAMES}

class AccountingTests(unittest.TestCase):
    def test_registered_counts(self):
        kk=keys();self.assertEqual(len(kk),900);self.assertEqual(sum(map(attempts,kk)),108)
        self.assertEqual(sum(k[3]=='name'for k in kk),204)
        self.assertEqual(sum(k[3]=='fit'for k in kk),306)
    def test_m17(self):
        rows,_=sample();self.assertEqual(sum(r['weight']for r in rows),1)
        x,n=score_level(rows,'S1');self.assertEqual((x['m17']-x['day']-x['within']).sign(),0)
        self.assertEqual((sum((v['within']for v in n.values()),E())-x['within']).sign(),0)
    def test_each_name_full_within(self):
        rows,_=sample();lv,nn=score_level(rows,'S1')
        zbar=sum(r['weight']*binary(r['Y'])/binary(r['answer']['S'][1])for r in rows)
        for r in rows:
            y=binary(r['Y']);f=binary(r['answer']['S'][1]);w=r['weight']
            exact=w*E.terms(y/f/zbar-1,[(y,-1),(f,1),(zbar,1)])
            self.assertEqual((nn[r['ticker']]['within']-exact).sign(),0)
    def test_contrast_decompositions(self):
        rows,_=sample()
        for new,base in PAIRS:
            c,nn,dt=score_contrast(rows,new,base)
            self.assertEqual((c['m17']-c['P']-c['J']).sign(),0)
            self.assertEqual((c['m17']-c['gain']+c['harm']).sign(),0)
            self.assertEqual((c['within']-sum((v['within']for v in nn.values()),E())).sign(),0)
            self.assertEqual((c['m17']-sum(dt.values(),E())).sign(),0)
    def test_continuous_eligibility(self):
        rows,_=sample();s=score_contrast(rows,'S1','S0')[0];c=score_contrast(rows,'C1','C0')[0]
        self.assertEqual(s['eligible_rows'],c['eligible_rows']);self.assertEqual(c['changed_rows'],1)
    def test_no_support(self):
        rows,models=sample();rows[0]['answer']['eta']=Q(0)
        for r in rows:r['answer']['eta']=Q(0)
        self.assertEqual(support(rows,models,True)[0],'unavailable')
    def test_zero_beta_is_fail_not_missing(self):
        rows,models=sample()
        for r in rows:r['answer']['S']=[1.]*3;r['answer']['C']=[1.]*3;r['answer']['mu']=[1.]*3
        self.assertEqual(support(rows,models,True)[0],'available')
        cs={p:score_contrast(rows,*p)for p in PAIRS};dg=[mean_diagnostics(rows,i)for i in range(3)]
        self.assertEqual(decision(rows,models,True,cs,dg)[0],'fail')
    def test_structural_names(self):
        rows,models=sample()
        for r in rows[8:]:r['answer']['eta']=Q(0)
        self.assertEqual(support(rows,models,True)[0],'insufficient_support')
        self.assertEqual(support(rows,models,False)[0],'available')
    def test_common_nine_names(self):
        rows,models=sample();fake={}
        for k,p in enumerate(PAIRS[:2]):
            names={n:{'m17':E(1 if (i<9 if k==0 else i>=8)else -1)}for i,n in enumerate(NAMES)}
            for r in rows:r['answer']['S']=[1.,2.,1.5]
            c=dict(m17=E(1),J=E(1),eligible_gain=E(1),within=E(1),without_largest=E(1))
            fake[p]=(c,names,{})
        dg=[dict(MSE_Y=Q(2),MSE_D=Q(2)),dict(MSE_Y=Q(1),MSE_D=Q(1)),dict(MSE_Y=Q(2),MSE_D=Q(2))]
        self.assertEqual(decision(rows,models,True,fake,dg),('fail','common_changed_winning_names'))
    def test_feature_mse_and_NA(self):
        rows,models=sample();r=feature_diagnostics(rows,models)
        self.assertEqual(r['mse'],r['residual_energy']);self.assertEqual(r['R2'],1-r['mse']/r['constant'])
        self.assertEqual(feature_diagnostics(rows[:-1],models)['reason'],'empty_name')
    def test_bias_error_identity(self):
        rows,_=sample();d=mean_diagnostics(rows,1)
        expected=sum(r['weight']*(1-binary(r['B'])/binary(r['XP']))**2*((binary(r['answer']['mu'][1])-binary(r['Y']))/binary(r['B']))**2 for r in rows)
        self.assertEqual(d['MSE_D'],expected)
    def test_status_order(self):
        self.assertEqual(verdict(['pass']*2+['fail']*2,'pass',3),'fail')
        self.assertEqual(verdict(['pass']*3+['unavailable'],'pass',3),'pass')
        self.assertEqual(verdict(['pass']*2+['unavailable']*2,'fail',3),'unavailable')
        self.assertEqual(verdict(['pass']*4,'insufficient_support',3),'insufficient_support')
    def test_equal_source_cost(self):
        rows,_=sample()
        for r in rows:r['answer']['S']=[1.]*3
        c,_,_=score_contrast(rows,'S1','S0')
        self.assertEqual(c['m17'].sign(),0);self.assertEqual(c['changed_rows'],0)

if __name__=='__main__':unittest.main()
