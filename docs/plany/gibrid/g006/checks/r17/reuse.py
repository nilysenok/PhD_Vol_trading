"""Reuse four sealed internal blocks; certify criteria from intervals, not display text."""
from fractions import Fraction as Q
from account_r17 import support


def above(x,threshold=Q(0)):
    if isinstance(x,dict):
        lo,hi=Q(x['lo']),Q(x['hi'])
        if lo>threshold:return True
        if hi<=threshold:return False
        if x.get('sign')==0:return Q(0)>threshold
        raise ArithmeticError('sealed interval insufficient for strict threshold')
    return Q(x)>threshold


def internal_decision(ledger,rows,models):
    status,reason=support(rows,models,False)
    if status!='available':return dict(status=status,reason=reason)
    means={r['rule']:r['values']for r in ledger if r['kind']=='mean_diag'}
    contrasts={r['rule']:r['values']for r in ledger if r['kind']=='contrast'}
    for key,base in [('S1/S0','mu0'),('S1/SE','muE')]:
        s=contrasts[key]
        ok=above(s['m17'],Q(1,10**10))and above(s['J'])and above(s['eligible_gain'])
        ok&=Q(means[base]['MSE_Y'])>Q(means['mu1']['MSE_Y'])
        ok&=Q(means[base]['MSE_D'])>Q(means['mu1']['MSE_D'])
        if not ok:return dict(status='fail',reason='numeric_criterion')
    return dict(status='pass',reason='')
