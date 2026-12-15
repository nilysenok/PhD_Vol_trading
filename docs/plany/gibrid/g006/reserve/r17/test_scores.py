"""Independent direct formulas on synthetic values, no historical IO."""
from datetime import date,timedelta
from decimal import Decimal,localcontext
from fractions import Fraction as Q
from model import Fit,query,NAMES
from scores import score,contrast,mean_diagnostic,mean_gain,feature_diagnostic,action_interaction
from report import aggregate
from numeric import I,total
from status import decision,verdict


def bundle(branch='E2016',block='2016'):
    year=int(block[:4]);month=1 if len(block)==4 else 3*int(block[-1])-2
    cut=f'{year}-{month:02d}-01';rows=[];fits={}
    for i,name in enumerate(NAMES):
        f=Fit(branch,name,cut,22,22,True,C=Q(1),qbar=Q(1),beta1=(Q(0),Q(0),Q(2)),var_b=Q(1))
        fits[name]=f
        for j in range(3):
            s=f'{year}-{month:02d}-{4+j:02d}'
            B=1.+i/20;XP=B*(1.2+j/10);T=XP*(1.1+(i+j)%3/10)
            row=query(f,dict(branch=branch,block=block,h=22,ticker=name,s=s,
                            B=float(B),XP=float(XP),T=float(T),ready_T=True))
            row.update(tp=(date.fromisoformat(s)+timedelta(days=22)).isoformat(),
                       Y=float(B*(2+i/100)),status='ok',num='1',den='51')
            rows.append(row)
    return dict(rows=rows,fits=fits)


def test_score_direct_decimal_and_m17_root():
    rows=bundle()['rows'];s=score(rows,'S1')
    with localcontext() as c:
        c.prec=120
        direct=Decimal(0)
        for r in rows:
            y,f=Decimal.from_float(r['Y']),Decimal.from_float(r['S1'])
            z=y/f;direct+=(z-z.ln()-1)/Decimal(51)
    assert s['qlike'].lo < direct < s['qlike'].hi
    value=s['day']+s['within'];assert value.lo<=s['qlike'].hi and value.hi>=s['qlike'].lo


def test_individual_within_full_formula():
    rows=bundle()['rows']
    for j,r in enumerate(rows):r['S1']=float(r['B']*(1.03+(j%17)/30))
    c,n,d=contrast(rows,'S1','S0')
    expected={name:Decimal(0) for name in NAMES}
    with localcontext() as ctx:
        ctx.prec=120
        for day in {r['tp'] for r in rows}:
            group=[r for r in rows if r['tp']==day]
            z0=[Decimal.from_float(r['Y'])/Decimal.from_float(r['S0']) for r in group]
            z1=[Decimal.from_float(r['Y'])/Decimal.from_float(r['S1']) for r in group]
            a,b=sum(z0)/len(group),sum(z1)/len(group)
            for r,u,v in zip(group,z0,z1):
                u,v=u/a,v/b
                expected[r['ticker']]+=(u-u.ln()-1-v+v.ln()+1)/Decimal(51)
    for name in NAMES:
        v=n[name]['within_gain'];assert v.lo < expected[name] < v.hi
    v=total(r['within_gain'] for r in n.values())
    assert v.lo<=c['within_gain'].hi and v.hi>=c['within_gain'].lo


def test_mean_price_error_and_signed_bias():
    rows=bundle()['rows'];d=mean_diagnostic(rows,'1')
    direct=Q(0);bias=Q(0)
    for r in rows:
        w=Q(1,51);B,XP,Y,mu=map(Q,(r['B'],r['XP'],r['Y'],r['mu1']))
        a=1-B/XP;e=(mu-Y)/B
        direct+=w*a*a*e*e;bias+=w*(mu-Y)
    assert d['MSE_D'].lo<=I.of(direct).mid()<=d['MSE_D'].hi
    assert d['bias_Y'].sign()==(bias>0)-(bias<0)
    gain=mean_gain(rows,'S1','SE')
    assert gain['mean_gain_Y'].sign()>0


def test_same_mu_exact_zero_not_interval_difference():
    rows=bundle()['rows']
    for r in rows:r['mu1']=r['mu0'];r['S1']=r['S0'];r['C1']=r['C0']
    assert mean_gain(rows,'S1','S0')['mean_gain_Y'].sign()==0
    assert contrast(rows,'S1','S0')[0]['D'].sign()==0
    assert action_interaction(rows,'S0','C0').sign()==0


def test_feature_forecastability_R2_no_clip():
    b=bundle();r=feature_diagnostic(b['rows'],b['fits'])
    assert r['R2'].sign()==0
    for row in b['rows']:row['_bhat']=Q(100)
    r=feature_diagnostic(b['rows'],b['fits'])
    assert r['R2'].sign()<0
    for row in b['rows']:row['b']=0.;row['_eta']=Q(0);row['_bhat']=Q(0)
    r=feature_diagnostic(b['rows'],b['fits'])
    assert r['R2'] is None and r['reason']=='zero_constant_error'


def test_full900_synthetic_registry():
    blocks={}
    for branch,year in (('E2016',2016),('E2018',2018)):
        names=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        for block in names:blocks[branch,block]=bundle(branch,block)
    out=aggregate(blocks)
    assert len(out['ledger'])==900 and sum(r['attempts'] for r in out['ledger'])==108
    assert len(out['decision'])==18 and len(out['verdict'])==3
    assert all(r['full_openings']==r['test2019_openings']==0 for r in out['ledger'])


def test_structural_no_eta_unavailable_vs_zero_fitted_effect_fail():
    b=bundle();rows=b['rows'];fits=b['fits']
    comps={pair:contrast(rows,*pair) for pair in (('S1','S0'),('S1','SE'))}
    for pair,v in comps.items():v[0].update(mean_gain(rows,*pair))
    means={k:mean_diagnostic(rows,k) for k in ('0','1','E')}
    # Available nonzero eta but learned effect zero is a model failure.
    for r in rows:
        r['mu1']=r['muE']=r['mu0'];r['S1']=r['SE']=r['S0']
    comps={pair:contrast(rows,*pair) for pair in (('S1','S0'),('S1','SE'))}
    for pair,v in comps.items():v[0].update(mean_gain(rows,*pair))
    assert decision(rows,fits,comps,means,True)['status']=='fail'
    for r in rows:r['eta_zero']=True
    assert decision(rows,fits,comps,means,True)['reason']=='U_empty'


def test_branch_quarter_counts_joint_not_separate_gates():
    ds=[]
    for branch,year in (('E2016',2016),('E2018',2018)):
        blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        required=3 if year==2016 else 9
        for i,block in enumerate(blocks):
            ds.append(dict(branch=branch,block=block,outer=int(block==str(year)),
                           status='pass' if i<required or block==str(year) else 'fail'))
    assert verdict(ds)[-1]['status']=='pass'
    ds[0]['status']='fail'
    assert verdict(ds)[0]['status']=='fail'
    ds[0]['status']='unavailable';ds[1]['status']='unavailable'
    assert verdict(ds)[0]['status']=='unavailable'


def test_outer_winning_names_must_intersect_same_names():
    b=bundle();rows=b['rows'];fits=b['fits']
    positive=I.of(1)
    common=dict(D=positive,J=positive,eligible_gain=positive,mean_gain_Y=positive,
                mean_gain_D=positive,within_gain=positive,without_max=positive)
    left={name:dict(eligible_changed=1,mean_gain=I.of(int(i<9))) for i,name in enumerate(NAMES)}
    right={name:dict(eligible_changed=1,mean_gain=I.of(int(i>=8))) for i,name in enumerate(NAMES)}
    comparisons={('S1','S0'):(common,left,{}),('S1','SE'):(common,right,{})}
    r=decision(rows,fits,comparisons,{},True)
    assert r['status']=='fail' and r['common_winners']==1
    comparisons['S1','SE']=(common,left,{})
    assert decision(rows,fits,comparisons,{},True)['status']=='pass'


def test_feature_zero_fraction_respects_equal_names_not_row_count():
    b=bundle();rows=b['rows']
    for r in rows:r['_eta']=Q(int(r['ticker']!=NAMES[0]))
    # One name has more admissible hypothetical queries, but still mass 1/17.
    rows+= [dict(r) for r in rows if r['ticker']==NAMES[0]]
    out=feature_diagnostic(rows,b['fits'])
    assert out['zero_fraction'].lo<=I.of(Q(1,17)).mid()<=out['zero_fraction'].hi
