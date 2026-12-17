"""POLISH2 supplied-only continuation/cache fixture; no actual θ or source IO."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_fit_polish2 as r


def check():
    with patch.object(r,'preflight',side_effect=AssertionError('EARLY_IO')):
        try:r.run()
        except PermissionError:pass
        else:raise AssertionError('DEFAULT_DENY')
    calls=[]
    def source(end):calls.append(end);return object()
    def execute(c,cfg,code,old,load,native,all_cuts,polisher):
        assert all_cuts and polisher is r.base.polish and c['options']['gtol']==1e-10
        for end in ('2016-12-31','2018-12-31'):assert load(end) is load(end)
        return 0
    with patch.object(r.base,'execute',side_effect=execute):
        assert r.execute(dict(options=dict(gtol=1e-10)),'a','b',{},source,None)==0
    assert calls==['2016-12-31','2018-12-31']
    grad=np.full(222,1e-11);d=np.zeros(222);f=d.copy();f[0]=1.
    def point(theta,iterations):
        return dict(theta=theta,gradient=grad,J=2-float(theta[0]),iterations=iterations,objective_calls=500,
            passed=True,status='CONVERGED',original_certificate_equal=True,gradient_criterion_met=True,free_gradient_inf=1e-11)
    old=dict(status='COMPLETED',passed=True,diagonal=point(d,500),full=point(f,600),
        selected='FULL',selected_theta=f,location=np.zeros(17),spectral={'old_original_start':'UNCHANGED'})
    opts=dict(gtol=1e-10,maxiter=2000,certificate_atol=2e-9,certificate_rtol=2e-9)
    seen=[]
    def refine(p,free,location,prepared,tau,options):
        seen.append((p['iterations'],len(free),options['gtol']));return dict(p,iterations=p['iterations']+1)
    def evaluate(theta,*args):return dict(J=2-float(theta[0]),gradient=grad,mean=np.zeros(18),covariance=np.eye(18))
    with patch('models_v2.gl3v.gibrid.dynamic_joint_a.gradient.evaluate',side_effect=evaluate),patch('models_v2.gl3v.gibrid.dynamic_joint_a.optimizer_start.location',return_value=np.zeros(17)):
        out=r.base.polish(old,SimpleNamespace(batches=[SimpleNamespace(day=12345)]),1.,opts,refine)
        assert seen==[(500,204,1e-10),(600,222,1e-10)] and out['passed'] and out['selected']=='FULL'
        assert out['diagonal']['terminal_day']==12345 and out['full']['terminal_covariance'].shape==(18,18)
        exhausted=deepcopy(old);exhausted['diagonal']['iterations']=2000;exhausted['diagonal']['gradient']=np.full(222,1e-9)
        try:rejected=r.base.polish(exhausted,SimpleNamespace(batches=[SimpleNamespace(day=12345)]),1.,opts,refine)
        except ValueError:pass
        else:assert not rejected['passed'],'EXHAUSTED_BUDGET_ACCEPTED'
    assert old['diagonal']['iterations']==500 and old['full']['iterations']==600
    print('PASS fake POLISH2: ownD/FULL continuation,1e-10,remainingbudget,sourcecache,terminalstates,defaultdeny; actual0')


if __name__=='__main__':check()
