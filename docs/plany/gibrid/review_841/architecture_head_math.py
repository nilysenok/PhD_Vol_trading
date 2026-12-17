"""Original-coordinate dense HEAD841 independent certificates and issuance."""
from decimal import Decimal,localcontext
import json
import numpy as np
import mpmath as mp
from . import architecture_canonical as ref
from .architecture_issue import issue


def problem(arrays,rule,Y,LJ):
    X=arrays['XA']
    if rule!='A':X=np.column_stack((X,arrays['Xq']))
    if rule=='S':X=np.column_stack((X,arrays['source_u']))
    take=arrays['take'];counts=arrays['counts'][arrays['train_i'][take]]
    return ref.Original(X,ref.responses(Y,LJ),int(arrays['geometry_D']),counts,
        arrays.get('geometry_M'),len(arrays['active']),shape=rule=='S',level=rule!='A')


def parameters(arrays,rule,objective):
    prefix=rule+'_';strings=arrays[prefix+'beta_decimal'];m=len(arrays['active']);p=objective.p
    assert int(arrays[prefix+'beta_decimal_precision'])==40
    result=ref.certify(objective,strings)
    np.testing.assert_array_equal(arrays[prefix+'original_design'],objective.X)
    assert tuple(map(Decimal,map(str,arrays[prefix+'original_rho_decimal'])))==objective.rho
    assert tuple(map(Decimal,map(str,arrays[prefix+'original_weights_decimal'])))==objective.w
    with localcontext(ref.CTX):
        P=np.full((p,p),Decimal(0),object)
        for j in range(p):P[j,j]=Decimal(22)/17 if j<3*m else Decimal(22)
        if rule!='A':
            for i in range(15):
                for j in range(15):P[3*m+5+i,3*m+5+j]=Decimal(22)*Decimal.from_float(float(arrays['geometry_M'][i,j]))
    np.testing.assert_array_equal(np.array([[Decimal(str(v)) for v in row] for row in arrays[prefix+'original_penalty_decimal']],object),P)
    np.testing.assert_array_equal(arrays[prefix+'original_penalty_hessian'],np.array(P,float))
    np.testing.assert_array_equal(arrays[prefix+'weights'],np.array(objective.w,float))
    np.testing.assert_array_equal(arrays[prefix+'weight_num'],arrays['geometry_weight_num'])
    np.testing.assert_array_equal(arrays[prefix+'weight_den'],arrays['geometry_weight_den'])
    cert=json.loads(str(arrays[prefix+'certificate_json']))
    assert cert['original_certificate'] is True and cert['precision']==40 and cert['accumulation']=='DIRECT_ORIGINAL_DENSE_DECIMAL40'
    with mp.workdps(55):
        assert abs(mp.mpf(cert['objective_decimal'])-result['raw'])<=mp.mpf('1e-25')*max(1,abs(result['raw']))
        assert abs(mp.mpf(cert['penalty_decimal'])-result['penalty'])<=mp.mpf('1e-25')*max(1,abs(result['penalty']))
        difference=max(abs(mp.mpf(a)-b) for a,b in zip(cert['gradient_decimal'],result['gradient']))
        assert difference<=mp.mpf('1e-24')*max(1,result['gradient_inf'])
    beta=np.array(strings,float);private=np.zeros((17,3));private[arrays['active']]=beta[:3*m].reshape(m,3)
    np.testing.assert_array_equal(arrays[prefix+'private'],private)
    np.testing.assert_array_equal(arrays[prefix+'shared'],beta[3*m:])
    return beta,float(result['gradient_inf'])


def issuance(arrays,betas):
    policy=str(arrays['policy']);outputs={}
    for prefix in ('query','civil'):
        anchor=arrays[prefix+'_LJ'];ready=np.zeros(anchor.shape,bool);forecasts=[];etas=[]
        for rule,neutral in (('A',False),('L',False),('S',False),('S',True)):
            if policy=='COLD_LJ':f,b=anchor.copy(),np.zeros_like(anchor)
            else:
                fitted_rule='A' if policy=='A_ONLY' else rule
                f,b,ready=issue(betas[fitted_rule],arrays['active'],arrays[prefix+'_z'],arrays[prefix+'_C'],
                    arrays[prefix+'_level'][:,:3],arrays[prefix+'_u'],arrays[prefix+'_common_ready'],
                    arrays[prefix+'_joint_ready'],anchor,fitted_rule,neutral=neutral)
            forecasts.append(f);etas.append(b)
        outputs[prefix]=dict(forecasts=np.array(forecasts),eta=np.array(etas),ready=ready)
    return outputs


def support(arrays,output):
    counts=np.zeros((17,3),int);f=output['forecasts'];ready=output['ready']
    for i in arrays['active']:
        at=ready[:,i];counts[i]=[at.sum(),(abs(np.log(f[2,at,i]/f[1,at,i]))>1e-12).sum(),(abs(np.log(f[2,at,i]/f[3,at,i]))>1e-12).sum()]
    return counts,bool(((counts[arrays['active']]>=22).all(axis=1)).sum()>=9)
