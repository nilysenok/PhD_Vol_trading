"""Synthetic model/linear-algebra checks. Never imports historical loaders."""
from copy import deepcopy
from fractions import Fraction as Q
from datetime import date,timedelta
from unittest.mock import patch
import math
import pytest
from model import fit,query,Fit,RULES,NAMES
from features import round_log
from linear import solve,ridge,project,independent,dot


def training(n=40,branch='E2016',ticker='AFLT'):
    rows=[]
    for j in range(n):
        s=date(2015,1,1)+timedelta(days=j)
        B=1.+j/101;XP=B*(1.1+(j%5)/47);T=XP*(0.9+(j%7)/19)
        rows.append(dict(branch=branch,block='2015Q1',h=22,ticker=ticker,s=s.isoformat(),
                         tp=(s+timedelta(days=22)).isoformat(),Y=0. if j==3 else B*(0.8+(j%7)/10),
                         B=float(B),XP=float(XP),T=float(T),ready_T=True,real=True))
    return rows


def request(**extra):
    r=dict(branch='E2016',block='2015Q2',h=22,ticker='AFLT',s='2015-04-02',
           B=1.4,XP=1.7,T=2.,ready_T=True)
    r.update(extra);return r


def test_exact_linear_system():
    a=[[Q(3),Q(1)],[Q(1),Q(2)]];b=[Q(7),Q(5)]
    c=solve(a,b)
    assert all(dot(row,c)==v for row,v in zip(a,b))
    with pytest.raises(ArithmeticError):solve([[Q(1),Q(1)]]*2,[Q(1),Q(2)])


def test_ridge_full_constant_dependent_columns():
    x=[(Q(j),Q(2*j),Q(3)) for j in range(30)]
    _,_,beta,g,_,kept=ridge(x,[Q(1+j) for j in range(30)])
    assert len(beta)==3 and len(kept)==1 and beta[2]==0
    assert beta[1]==2*beta[0]


def test_projection_rank_zero_one_two():
    x=[(Q(j),Q(2*j)) for j in range(30)];y=[Q(5+3*j) for j in range(30)]
    center,bar,gamma,k=project(x,y)
    assert k==(0,) and gamma==(Q(3),Q(0))
    assert all(bar+dot([a-b for a,b in zip(r,center)],gamma)==v for r,v in zip(x,y))
    assert project([(Q(1),Q(1))]*30,y)[3]==()
    x=[(Q(j),Q(j*j)) for j in range(30)]
    assert project(x,y)[3]==(0,1)


def test_fit_21_22_and_zero_kept():
    assert not fit(training(21),'2015-04-01','AFLT','E2016').ready
    f=fit(training(22),'2015-04-01','AFLT','E2016')
    assert f.ready and f.n==22 and f.dates==22
    assert f.qbar>=0


def test_mu_control_identity_and_menu():
    f=fit(training(),'2015-04-01','AFLT','E2016')
    r=query(f,request())
    assert r['identity_checked']
    assert all(r[k]>0 for k in RULES)
    assert all(r[k] in (r['B'],r['XP']) for k in ('S0','S1','SE'))
    assert all(min(r['B'],r['XP'])<=r[k]<=max(r['B'],r['XP']) for k in ('C0','C1','CE'))


def test_cold_has_actual_b_but_no_projection():
    f=fit([],'2015-04-01','AFLT','E2016');r=query(f,request())
    assert all(r[k]==r['B'] for k in RULES)
    assert r['b']==round_log(Q(2.)/Q(1.7)) and r['bhat'] is None


def test_false_current_T_readiness_common_baseline():
    f=fit(training(),'2015-04-01','AFLT','E2016')
    r=query(f,request(ready_T=False))
    assert r['mu0']==r['mu1']==r['muE']
    assert r['S0']==r['S1']==r['SE'] and r['C0']==r['C1']==r['CE']


def test_equal_T_not_inferred_readiness():
    f=fit(training(),'2015-04-01','AFLT','E2016')
    a=query(f,request(T=1.7,ready_T=True));b=query(f,request(T=1.7,ready_T=False))
    assert a['active'] and not b['active']
    assert a['b']==0


def test_constant_b_no_new_ridge_prior():
    rows=training()
    for r in rows:r['T']=r['XP']
    f=fit(rows,'2015-04-01','AFLT','E2016')
    assert f.var_b==0 and f.beta1[:2]==f.beta0 and f.beta1[2]==0
    p=query(f,request());assert p['mu0']==p['mu1']==p['muE']


def test_tp_equal_cut_and_future_rows_excluded():
    rows=training();cut='2015-04-01'
    expected=fit(rows,cut,'AFLT','E2016')
    extra=deepcopy(rows[0]);extra.update(s='2015-03-10',tp=cut,Y=1e200)
    f=fit(rows+[extra],cut,'AFLT','E2016')
    assert f==expected
    future=deepcopy(rows[0]);future.update(s='2015-04-02',tp='2015-05-02',Y=1e200)
    assert fit(rows+[future],cut,'AFLT','E2016')==expected


def test_future_mutation_physical_cut():
    rows=training();cut='2015-04-01';past=fit(rows,cut,'AFLT','E2016')
    later=training(10,branch='E2018')
    assert fit(rows+later,cut,'AFLT','E2016')==past
    with patch('builtins.open',side_effect=AssertionError('no files')):
        r=query(past,request())
        assert query(past,request())==r
    with pytest.raises(ValueError):query(past,request(Y=0.))
    with pytest.raises(ValueError):query(past,request(tp='2015-05-01'))


def test_unit_scaling_exact_powers_two():
    rows=training();r=request();f=fit(rows,'2015-04-01','AFLT','E2016');base=query(f,r)
    for fac in (0.25,8.):
        data=[dict(a,**{k:a[k]*fac for k in ('B','XP','T','Y')}) for a in rows]
        rf=fit(data,'2015-04-01','AFLT','E2016')
        value=query(rf,dict(r,**{k:r[k]*fac for k in ('B','XP','T')}))
        assert rf.beta0==f.beta0 and rf.beta1==f.beta1 and rf.gamma==f.gamma
        for key in (*RULES,'mu0','mu1','muE'):assert value[key]==base[key]*fac


def test_current_b_only_changes_permitted_model():
    f=fit(training(),'2015-04-01','AFLT','E2016')
    a=query(f,request(T=1.8));b=query(f,request(T=2.2))
    assert a['mu0']==b['mu0'] and a['muE']==b['muE'] and a['_bhat']==b['_bhat']


def test_negative_mu_and_both_clip_edges():
    f=Fit('E2016','AFLT','2015-04-01',22,22,True,C=Q(1),qbar=Q(-1))
    low=query(f,request())
    assert low['mu0']==0. and low['C0']==min(low['B'],low['XP'])
    f.qbar=Q(100)
    high=query(f,request());assert high['C0']==max(high['B'],high['XP'])


def test_equal_prices_and_no_T_action():
    f=fit(training(),'2015-04-01','AFLT','E2016')
    r=query(f,request(B=1.,XP=1.,T=100.))
    assert all(r[k]==1. for k in RULES)
    assert all(r['codeS'+k]=='B' for k in ('0','1','E'))


def test_better_mean_can_leave_action_unchanged_and_wrong_change_is_costly():
    from numeric import gain
    f=Fit('E2016','AFLT','2015-04-01',22,22,True,C=Q(1),qbar=Q(11,10))
    a=query(f,request(B=1.,XP=2.,T=2.))
    f.qbar=Q(12,10)
    b=query(f,request(B=1.,XP=2.,T=2.))
    assert a['mu0']!=b['mu0'] and a['S0']==b['S0']==1.
    f.qbar=Q(3,2)
    c=query(f,request(B=1.,XP=2.,T=2.))
    assert c['S0']==2. and gain(1.,1.,c['S0']).sign()<0
