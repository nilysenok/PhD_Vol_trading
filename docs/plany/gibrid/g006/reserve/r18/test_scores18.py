"""Direct registered formula checks on artificial values, without source IO."""
from fractions import Fraction as Q
from decimal import Decimal,localcontext
from datetime import date,timedelta
from constants import NAMES,all_blocks
from model import Fit
from prediction import query
from numeric import I,total
from scores import score,contrast,mean_diagnostic,feature_diagnostic,mean_gain
from price import diagnostic
from report import aggregate
from status import preliminary,decision,verdict
from exports import serialize


def bundle(branch='E2016',block='2016'):
    year=int(block[:4]);month=1 if len(block)==4 else 3*int(block[-1])-2;cut=f'{year}-{month:02d}-01'
    rows=[];fits={}
    for i,name in enumerate(NAMES):
        f=Fit(branch,name,cut,22,22,True,C=Q(1),qbar=Q(1),centers=(Q(0),)*4,
              beta0=(Q(0),)*2,betaR=(Q(0),)*3,betaJ=(Q(0),Q(0),Q(0),Q(2)),
              gamma=(Q(0),)*3,varb=Q(1),varz=Q(1),ranks=(0,0,0,0))
        fits[name]=f
        for j in range(3):
            s=f'{year}-{month:02d}-{4+j:02d}';d=(date.fromisoformat(s)-timedelta(days=1)).isoformat()
            B=1.+i/20;XP=B*(1.2+j/10)
            row=query(f,dict(branch=branch,block=block,h=22,ticker=name,s=s,d=d,B=B,XP=XP,
                             T=XP*1.1,ready_T=True,z=float(0.25+j/20),z_next=-0.125))
            row.update(tp=(date.fromisoformat(s)+timedelta(days=22)).isoformat(),Y=float(B*(2+i/100+j/10)),status='ok',num=1,den=51)
            rows.append(row)
    return dict(rows=rows,fits=fits)


def test_qlike_and_individual_within_direct_decimal():
    rows=bundle()['rows'];out=score(rows,'S_J')
    with localcontext() as c:
        c.prec=120;direct=Decimal(0);named={name:Decimal(0) for name in NAMES}
        for r in rows:
            y,f=Decimal.from_float(r['Y']),Decimal.from_float(r['S_J']);z=y/f
            direct+=(z-z.ln()-1)/Decimal(51)
        assert out['qlike'].lo<direct<out['qlike'].hi
        for day in {r['tp'] for r in rows}:
            group=[r for r in rows if r['tp']==day]
            z0=[Decimal.from_float(r['Y'])/Decimal.from_float(r['S_R']) for r in group]
            z1=[Decimal.from_float(r['Y'])/Decimal.from_float(r['S_J']) for r in group]
            a,b=sum(z0)/len(group),sum(z1)/len(group)
            for r,u,v in zip(group,z0,z1):
                u,v=u/a,v/b;named[r['ticker']]+=(u-u.ln()-v+v.ln())/Decimal(51)
    _,parts,_=contrast(rows,'S_J','S_R')
    for name in NAMES:assert parts[name]['within_gain'].lo<named[name]<parts[name]['within_gain'].hi


def test_price_diagnostic_uses_all_eval_original_mass():
    rows=bundle()['rows']
    for r in rows:r['S_J']=r['S_R']
    rows[0]['S_J']=rows[0]['XP']
    p=diagnostic(rows,'S_J','S_R','J');exact=Q(0)
    for r in rows:
        d=1/Q(r['S_R'])-1/Q(r['S_J']);exact+=Q(1,51)*d*d*(Q(r['Y'])-Q(r['mu_J']))**2
    assert p['n_changed']==1 and p['changed_mass'].lo<=I.of(Q(1,51)).mid()<=p['changed_mass'].hi
    assert p['MSE_price'].lo<=I.of(exact).mid()<=p['MSE_price'].hi
    for r in rows:r['S_J']=r['S_R']
    p=diagnostic(rows,'S_J','S_R','R')
    assert p['price_status']=='degenerate_price' and p['sum_d2'].sign()==0 and p['meanDhat'].sign()==0


def test_original_MSE_D_not_changed_only_price():
    rows=bundle()['rows'];a=mean_diagnostic(rows,'J')
    for r in rows:r['S_J']=r['S_R']
    assert diagnostic(rows,'S_J','S_R','J')['MSE_price'].sign()==0
    assert a['MSE_D'].sign()>0 and mean_diagnostic(rows,'J')['MSE_D']==a['MSE_D']


def test_feature_mass_equal_names_and_no_Y_mask():
    b=bundle();rows=b['rows']
    for r in rows:
        r['_eta']=Q(int(r['ticker']!=NAMES[0]));r['_zhat']=Q(r['z'])-r['_eta'];r['Y']=None
    rows += [dict(r) for r in rows if r['ticker']==NAMES[0]]
    p=feature_diagnostic(rows,b['fits'])
    assert p['zero_fraction'].lo<=I.of(Q(1,17)).mid()<=p['zero_fraction'].hi
    for r in rows:r['_zhat']=Q(100)
    assert feature_diagnostic(rows,b['fits'])['R2'].sign()<0


def test_registered_1728_rows144_attempts36_repeat():
    blocks={(b,k):bundle(b,k) for b in ('E2016','E2018') for k in all_blocks(b)}
    out=aggregate(blocks)
    assert len(out['ledger'])==1728 and sum(r['attempts'] for r in out['ledger'])==144
    assert sum(r['repeat'] for r in out['ledger'])==36 and len(out['price_diagnostics'])==432
    assert len(out['decision'])==18 and len(out['verdict'])==3
    for row in out['ledger']:
        for k,v in row.items():
            if k.endswith('_status') and v in ('exact','interval'):
                base=k[:-7]
                assert Decimal(row[base+'_lo'])<=Decimal(row[base])<=Decimal(row[base+'_hi'])


def test_global_barrier_joint_quarters_and_names():
    support=[]
    for b in ('E2016','E2018'):
        for k in all_blocks(b):
            support.append(dict(branch=b,block=k,outer=int(k==b[1:]),fit_all=not k.endswith('Q1') or k[:4]!='2015',
                                n_Uh=0 if k=='2015Q1' else 17,n_Uh_names=17))
    assert preliminary(support)[0]
    support[-1]['n_Uh_names']=8
    passed,detail=preliminary(support)
    assert not passed and detail[0]['admitted'] and not detail[1]['admitted']
    support[-1]['n_Uh_names']=17;support[1]['n_Uh']=0
    assert not preliminary(support)[0]


def test_exact_and_NA_are_not_conflated():
    r=serialize(dict(zero=I.of(0),missing=None,reason='cold_n_lt22'))
    assert r['zero_status']=='exact' and r['zero']=='0'
    assert r['missing_status']=='NA' and r['missing_reason']=='cold_n_lt22'
    assert r['missing']==r['missing_lo']==r['missing_hi']==''


def test_nonzero_structural_support_but_zero_fitted_effect_is_fail():
    b=bundle();rows=b['rows']
    for r in rows:
        for k in ('J','E','L'):r['mu_'+k]=r['mu_R'];r['S_'+k]=r['S_R']
    contrasts={}
    for base in ('R','E','L'):
        v=contrast(rows,'S_J','S_'+base);v[0].update(mean_gain(rows,'S_J','S_'+base));contrasts['S_J','S_'+base]=v
    assert decision(rows,b['fits'],contrasts,True)['status']=='fail'
    for r in rows:r['eta_zero']=True
    assert decision(rows,b['fits'],contrasts,True)['reason']=='U_empty'


def test_same_nine_names_for_all_three_controls():
    b=bundle();rows=b['rows'];positive=I.of(1)
    c=dict(D=positive,J_cov=positive,eligible_gain=positive,mean_gain_Y=positive,
           mean_gain_D=positive,within_gain=positive,without_max=positive)
    left={n:dict(eligible_changed=1,mean_gain=I.of(int(i<9))) for i,n in enumerate(NAMES)}
    right={n:dict(eligible_changed=1,mean_gain=I.of(int(i>=8))) for i,n in enumerate(NAMES)}
    comps={('S_J','S_R'):(c,left,{}),('S_J','S_E'):(c,right,{}),('S_J','S_L'):(c,left,{})}
    result=decision(rows,b['fits'],comps,True)
    assert result['status']=='fail' and result['common_winners']==1
    assert decision(rows,b['fits'],comps,False)['status']=='pass'
    comps['S_J','S_E']=(c,left,{})
    assert decision(rows,b['fits'],comps,True)['status']=='pass'
