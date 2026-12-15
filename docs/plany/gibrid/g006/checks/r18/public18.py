"""Fixed export aliases and NA explanations; no new numerical statistics."""
from serialize18 import rows
from fractions import Fraction as Q
from numeric import Expression as E


def canonical(records):
    result=[]
    for r in records:
        kind=r['key'][3];v=dict(r['values'])
        if kind in ('loss','source_reference'):v.pop('mse_mu',None)
        if kind=='contrast'and'm17'in v:
            v['D']=v['m17'];v['J_cov']=v['J'];v.pop('mse_mu',None)
            for side,old in [('up','increase'),('down','decrease')]:
                net=v[old+'_gain'];negative=v['false_'+old+'_gain']
                v[side+'_gain']=net-negative;v[side+'_harm']=-negative;v[side+'_net']=net
            v['up']=v['increases'];v['down']=v['decreases']
            v['max_date']=v['largest_date'];v['without_max']=v['without_largest']
        if kind=='feature_diag'and v.get('status')=='NA':
            for k in ('MSE_pred','MSE_const','gain','residual_mse','zero_mass','R2'):v[k]=None
        if kind=='fit':
            if v.get('moments_sha')is None:v['moments_sha']='';v['moments_sha_reason']='cold_n_lt22'
        result.append(dict(r,values=v))
    return rows(result)
