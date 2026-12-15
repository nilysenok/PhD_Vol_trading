"""Registered price diagnostics on fixed endpoints and full original M17."""
from fractions import Fraction as Q
from numeric import I
from expression import gains
from rational_sum import tree_sum
from scores import w

FIELDS=('meanDhat','MSE_price','bias_price','sum_d2','changed_mass')


def diagnostic(rows,new,base,estimate):
    if not rows:return dict(dict.fromkeys(FIELDS),reason='empty_eval_name',price_status='NA')
    predicted=[];errors=[];bias=[];slope=[];changed=[];n_changed=0
    for r in rows:
        a=w(r);b,f,mu,Y=(Q(r[k]) for k in (base,new,'mu_'+estimate,'Y'))
        d=1/b-1/f;e=mu-Y
        predicted.append((a,mu,b,f));errors.append(a*d*d*e*e);bias.append(a*d*e)
        slope.append(a*d*d);changed.append(a*int(b!=f));n_changed+=b!=f
    sd=tree_sum(slope)
    return dict(meanDhat=gains(predicted),MSE_price=I.of(tree_sum(errors)),bias_price=I.of(tree_sum(bias)),
                sum_d2=I.of(sd),changed_mass=I.of(tree_sum(changed)),n_eval=len(rows),n_changed=n_changed,
                price_status='defined' if sd else 'degenerate_price')
