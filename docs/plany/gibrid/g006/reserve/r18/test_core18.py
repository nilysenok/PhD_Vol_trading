"""Synthetic fitting/query certificates; no historical modules/inputs."""
from fractions import Fraction as Q
from datetime import date,timedelta
from copy import deepcopy
from unittest.mock import patch
from decimal import Decimal,localcontext
import pytest
from constants import RULES
from model import fit
from prediction import query
from numeric import I
from linear import solve,dot,project
from composition import vector
from constants import NAMES


def training(n=50):
    out=[]
    for j in range(n):
        s=date(2015,1,2)+timedelta(days=j)
        B=1.+j/101;XP=B*(1.1+(j%5)/47);T=XP*(0.9+(j%7)/19)
        out.append(dict(branch='E2016',block='2015Q1',h=22,ticker='AFLT',s=s.isoformat(),
                        d=(s-timedelta(days=1)).isoformat(),tp=(s+timedelta(days=22)).isoformat(),
                        Y=0. if j==3 else B*(0.8+(j%7)/10),B=float(B),XP=float(XP),T=float(T),
                        ready_T=True,real=True,z=float(((j%7)-3)/8),z_next=float(((j%5)-2)/8)))
    return out


def request(**extra):
    row=dict(branch='E2016',block='2015Q2',h=22,ticker='AFLT',s='2015-04-02',d='2015-04-01',
             B=1.4,XP=1.7,T=2.,ready_T=True,z=0.25,z_next=-0.125)
    row.update(extra);return row


def test_shared_fit_and_21_22():
    assert not fit(training(21),'2015-04-01','AFLT','E2016').ready
    f=fit(training(22),'2015-04-01','AFLT','E2016')
    assert f.ready and f.n==22 and f.n_zero==1 and len(f.betaJ)==4
    assert len(f.keys_sha)==len(f.moments_sha)==64 and len(f.gamma)==3


def test_query_menu_identity_and_current_substitution():
    f=fit(training(),'2015-04-01','AFLT','E2016');a=query(f,request())
    b=query(f,request(z=-0.5))
    assert a['identity_checked'] and a['mu_R']==b['mu_R'] and a['mu_E']==b['mu_E']
    assert a['mu_L']==b['mu_L'] and a['_zhat']==b['_zhat']
    assert all(a[k]>0 for k in RULES)
    assert all(a['S_'+k] in (a['B'],a['XP']) for k in ('R','J','E','L'))
    assert all(min(a['B'],a['XP'])<=a['C_'+k]<=max(a['B'],a['XP']) for k in ('R','J','E','L'))


def test_inactive_T_uses_beta0_not_zero_b_full_fit():
    f=fit(training(),'2015-04-01','AFLT','E2016')
    r=query(f,request(ready_T=False,z=None,z_next=None,d='',T=1.7))
    assert len({r['mu_'+k] for k in ('R','J','E','L')})==1
    assert r['zhat'] is None and r['eta_zero'] is None and not r['active']
    with pytest.raises(ValueError):query(f,request(ready_T=False))


def test_constant_z_and_constant_b_separately():
    rows=training()
    for r in rows:r['z']=0.125
    f=fit(rows,'2015-04-01','AFLT','E2016');assert f.varz==0 and f.betaJ[:3]==f.betaR and f.betaJ[3]==0
    r=query(f,request());assert len({r['mu_'+k] for k in ('R','J','E','L')})==1
    rows=training()
    for r in rows:r['T']=r['XP']
    f=fit(rows,'2015-04-01','AFLT','E2016');assert f.varb==0 and f.betaR[:2]==f.beta0 and f.betaR[2]==0
    assert f.varz>0 and query(f,request())['active']


def test_exact_projection_ranks_zero_through_three():
    for rank in range(4):
        x=[tuple(Q(j**(k+1)) if k<rank else Q(0) for k in range(3)) for j in range(30)]
        center,bar,gamma,kept=project(x,[Q(1+2*j) for j in range(30)])
        assert len(kept)==rank
    with pytest.raises(ArithmeticError):solve([[Q(1),Q(1)]]*2,[Q(1),Q(2)])


def test_cold_actual_z_but_unknown_coefficients():
    f=fit([],'2015-04-01','AFLT','E2016');r=query(f,request())
    assert f.varz is None and f.centers is None and r['z']==0.25
    assert r['zhat'] is None and r['var_z_positive'] is None
    assert all(r[k]==r['B'] for k in RULES)


def test_equal_prices_and_no_source_T_as_action():
    f=fit(training(),'2015-04-01','AFLT','E2016');r=query(f,request(B=1.,XP=1.,T=100.))
    assert all(r[k]==1. for k in RULES)
    assert all(r['codeS_'+k]=='B' for k in ('R','J','E','L'))


def test_future_and_cut_equality_are_invisible():
    rows=training();cut='2015-04-01';f=fit(rows,cut,'AFLT','E2016')
    later=deepcopy(rows[0]);later.update(s='2015-03-10',d='2015-03-09',tp=cut,Y=1e200,z=-1.)
    assert fit(rows+[later],cut,'AFLT','E2016')==f
    later.update(s='2015-04-02',d='2015-04-01',tp='2015-05-01',Y=0.,z=1.)
    assert fit(rows+[later],cut,'AFLT','E2016')==f
    with patch('builtins.open',side_effect=AssertionError('no IO')):query(f,request())
    with pytest.raises(ValueError):query(f,request(Y=0.))
    with pytest.raises(ValueError):query(f,request(tp='2015-05-01'))


def test_power_two_units_leave_features_coefficients_and_codes():
    rows=training();r=request();f=fit(rows,'2015-04-01','AFLT','E2016');a=query(f,r)
    for scale in (0.25,8.):
        transformed=[dict(v,**{k:v[k]*scale for k in ('Y','B','XP','T')}) for v in rows]
        g=fit(transformed,'2015-04-01','AFLT','E2016')
        b=query(g,dict(r,**{k:r[k]*scale for k in ('B','XP','T')}))
        assert (f.beta0,f.betaR,f.betaJ,f.gamma)==(g.beta0,g.betaR,g.betaJ,g.gamma)
        for k in (*RULES,'mu_R','mu_J','mu_E','mu_L'):assert b[k]==a[k]*scale


def test_exact_midpoint_not_double_rounding_and_context_independent():
    lo=Decimal('0.0000071325804782850458154107401533250310346720058918382246775174626510587324602690032')
    hi=Decimal('0.0000071325804782850458154107401533250310346720058918382246775174626510587324602690033')
    for precision in (2,28,80,96):
        with localcontext() as c:
            c.prec=precision;m=I(lo,hi).mid();assert lo<m<hi
    assert I.of(0).export()=='0'
    assert I(Decimal('-3.1'),Decimal('-3.0')).mid()==Decimal('-3.05')


def test_composition_exact_center_before_RN_and_validation():
    values={n:(float(i+1),float((i+1)/2)) for i,n in enumerate(NAMES)}
    assert set(vector(values).values())=={0.}
    values[NAMES[0]]=(1.,1.);z=vector(values)
    assert z[NAMES[0]]==0.5 and z[NAMES[1]]==-0.03125
    values[NAMES[0]]=(1.,1.1)
    with pytest.raises(ValueError):vector(values)
    values[NAMES[0]]=(0.,0.)
    with pytest.raises(ValueError):vector(values)


def test_exact_linear_z_control_and_same_actions():
    from features import round_log
    rows=training()
    for r in rows:r['z']=round_log(Q(r['XP'])/Q(r['B']))
    f=fit(rows,'2015-04-01','AFLT','E2016')
    assert f.gamma==(Q(0),Q(1),Q(0)) and f.varz>0
    r=request();r['z']=round_log(Q(r['XP'])/Q(r['B']));out=query(f,r)
    assert out['eta_zero'] and out['mu_J']==out['mu_E'] and out['S_J']==out['S_E']


def test_neighbor_price_threshold_and_mean_RN64_ties_even():
    import math
    from decimal import Decimal,localcontext
    from numeric import compare_cost
    with localcontext() as c:
        c.prec=200;tau=2*Decimal(2).ln();near=float(tau)
        for m in (math.nextafter(near,-math.inf),near,math.nextafter(near,math.inf)):
            delta=Decimal(2).ln()-Decimal.from_float(m)/2
            assert compare_cost(m,2.,1.)==(delta>0)-(delta<0)
    f=fit(training(),'2015-04-01','AFLT','E2016');f.varz=Q(0)
    f.betaR=(Q(0),)*3
    one=1.;next1=math.nextafter(one,math.inf);next2=math.nextafter(next1,math.inf)
    f.qbar=(Q(one)+Q(next1))/2
    assert query(f,request(B=1.,XP=1.5,T=1.6))['mu_R']==one
    f.qbar=(Q(next1)+Q(next2))/2
    assert query(f,request(B=1.,XP=1.5,T=1.6))['mu_R']==next2


def test_zero_mean_and_both_continuous_clip_edges():
    f=fit(training(),'2015-04-01','AFLT','E2016');f.varz=Q(0)
    f.betaR=(Q(0),Q(-100),Q(0));f.qbar=Q(1)
    r=query(f,request());assert r['mu_R']==0. and r['C_R']==min(r['B'],r['XP'])
    f.betaR=(Q(0),)*3;f.qbar=Q(100)
    r=query(f,request());assert r['C_R']==max(r['B'],r['XP'])


def test_predictable_oracle_gap_without_conditional_mean_value():
    from numeric import compare_cost,loss
    # Both artificial regimes have conditional mean 2; only one has dispersion.
    assert Q(1,2)*(Q(1)+Q(3))==Q(2)
    assert compare_cost(2.,4.,1.)<0
    gap_constant=loss(2.,4.)-loss(2.,4.)
    gap_variable=(loss(1.,4.)-loss(1.,1.))/2
    assert gap_constant.lo<=0<=gap_constant.hi and gap_variable.sign()>0
    assert all(compare_cost(mu,4.,1.)<0 for mu in (2.,2.))
