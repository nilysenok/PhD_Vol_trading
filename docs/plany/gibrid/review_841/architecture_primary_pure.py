"""Independent canonical/mp55 primary841 crosscheck, invented fixtures only."""
from decimal import Decimal,localcontext
from fractions import Fraction
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
import mpmath as mp
from . import architecture_canonical as ref
from .architecture_geometry import private_design
from .architecture_issue import issue
from models_v2.gl3v.gibrid import options_head841 as primary,options_predict841 as predict

DOC=Path(__file__).resolve().parent
REPO=DOC.parents[3]
PRIMARY=('options_objective841.py','options_solve841.py','options_head841.py','options_fit841.py','options_predict841.py','options_head_synthetic841.py')


def fixture(m,scale):
    rng=np.random.default_rng(10841+m);days=32;n=days*m;index=np.tile(np.arange(m),days);day=np.repeat(np.arange(days),m)
    z=rng.normal(size=(n,3))*.3;c=rng.normal(size=(days,4))*.2;level=rng.normal(size=(days,3))*.2
    q=np.column_stack([level]+[c[:,j,None]*level for j in range(4)])
    u=rng.normal(size=days)*.2
    XA=np.column_stack((private_design(index,z,np.arange(m)),np.ones(n),c[day]))
    cp=np.column_stack((np.ones(days),c));G=np.einsum('ni,nj->ij',cp,cp,optimize=False)/days
    JB=scale*np.array([[0.,0.,0.],[0.,.3,.05],[0.,.05,.6]])
    M=np.eye(15)+np.kron(G,JB);w=Fraction(1,17)
    lj=rng.uniform(.0001,.001,n);Y=lj*np.exp(.1*z[:,0]+.03*q[day,1]+.02*u[day])
    g=dict(M=M,G=G,JB=JB,weights=np.full(n,float(w)),weight_num=np.full(n,'1'),weight_den=np.full(n,'17'),knots_valid=True)
    return dict(active=np.arange(m),XA=XA,Xq=q[day],source_u=u[day],geometry=g,rank=np.array([15,1]),policy='FULL'),dict(Y=Y,LJ=lj),days,np.full(n,days)


def main():
    records=[];maximum=0.;gradient=0.;issued_parameters={};own_beta={}
    for m in (9,17):
        spec,response,D,count=fixture(m,1. if m==9 else 1e6)
        for rule in ('A','L','S'):
            X=spec['XA']
            if rule!='A':X=np.column_stack((X,spec['Xq']))
            if rule=='S':X=np.column_stack((X,spec['source_u']))
            ratio=ref.responses(response['Y'],response['LJ'])
            problem=ref.Original(X,ratio,D,count,spec['geometry']['M'],m,shape=rule=='S',level=rule!='A')
            fitted=primary.fit_rule(spec,response,rule)
            assert int(fitted['beta_decimal_precision'])==40
            assert tuple(Decimal(str(v)) for v in fitted['original_rho_decimal'])==ratio
            assert tuple(Decimal(str(v)) for v in fitted['original_weights_decimal'])==problem.w
            np.testing.assert_array_equal(fitted['original_design'],X)
            with localcontext(ref.CTX):
                P=np.full((X.shape[1],X.shape[1]),Decimal(0),dtype=object)
                for j in range(len(P)):P[j,j]=Decimal(22)/17 if j<3*m else Decimal(22)
                if rule!='A':
                    for i in range(15):
                        for j in range(15):P[3*m+5+i,3*m+5+j]=Decimal(22)*Decimal.from_float(float(spec['geometry']['M'][i,j]))
            np.testing.assert_array_equal(np.array([[Decimal(str(v)) for v in row] for row in fitted['original_penalty_decimal']],object),P)
            result=ref.certify(problem,fitted['beta_decimal'])
            with mp.workdps(55):
                g=float(result['gradient_inf']);assert result['gradient_inf']<=mp.mpf('1e-11')
            solution=np.array(ref.solve(problem),float)
            error=float(abs(solution-np.array(fitted['beta_decimal'],float)).max());assert error<=1e-11
            maximum=max(maximum,error);gradient=max(gradient,g)
            if m==9:
                own_beta[rule]=solution
                issued_parameters[rule]=dict(private=fitted['private'],shared=fitted['shared'])
            records.append(dict(m=m,rule=rule,free=len(solution),beta_error=error,true_gradient=g))
    rng=np.random.default_rng(841);n=4;z=rng.normal(size=(n,17,3))*.2;z[:,9:]=np.nan
    c=rng.normal(size=(n,4))*.2;p=rng.normal(size=(n,3))*.2
    q=np.column_stack([p]+[c[:,j,None]*p for j in range(4)]);u=rng.normal(size=n)*.2
    common=np.ones((n,17),bool);joint=common.copy();joint[0,0]=False;common[1]=False
    c[1]=np.nan;p[1]=np.nan;q[1]=np.nan;u[1]=np.nan
    anchor=np.full((n,17),.0003)
    observed=predict.predict(dict(policy='FULL',active=np.arange(9),parameters=issued_parameters),anchor,z,c,q,u,common,joint)
    for k,rule in enumerate(('A','L','S','S')):
        f,b,ready=issue(own_beta[rule],np.arange(9),z,c,p,u,common,joint,anchor,rule,neutral=k==3)
        error=abs(f-observed['forecasts'][k]);assert error.max()<=1e-11 and (error/abs(f)).max()<=1e-11
    output=dict(passed=True,scope='PURE_PRIMARY841_VS_INDEPENDENT_CANONICAL_MP55',actual_inputs=0,actual_Y=0,quality=0,
        primary_source_sha256={n:sha256((REPO/'models_v2/gl3v/gibrid'/n).read_bytes()).hexdigest() for n in PRIMARY},
        records=records,coefficient_error_kind='float64_projection',original_PD_metadata_exact=True,max_beta_error=maximum,max_true_gradient=gradient,civil_issue_caps_masks=True)
    path=DOC/'architecture_primary_validation.json'
    if '--check' in sys.argv:
        old=json.loads(path.read_text())
        assert [{k:r[k] for k in ('m','rule','free')} for r in old['records']]==[{k:r[k] for k in ('m','rule','free')} for r in records]
        assert {k:v for k,v in old.items() if k not in ('records','max_beta_error','max_true_gradient')}=={k:v for k,v in output.items() if k not in ('records','max_beta_error','max_true_gradient')}
        assert maximum<=1e-11 and gradient<=1e-11
    else:
        with path.open('x') as out:json.dump(output,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS primary841 canonical A/L/S9+17 vsownmp55minima/certs/nativecivilissue; actual0')


if __name__=='__main__':main()
