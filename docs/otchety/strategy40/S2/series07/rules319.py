"""One-night orders require history, not the next session's turnover."""
import numpy as np
from k12dev import past
from .filters import (filter_orders,detail,fall,PAIRS,GROUPS,VARIABLE,MATCH,common_checks,power,FILES as OLD)
FILES=(*OLD,'filters.py')


def filters(p):
    def measures(k):
        x=p.low[:,:,k]*p.volume[:,:,k]
        x[~(p.present[:,:,53]&p.present[:,:,k])]=np.nan
        return past(x,5,10),past(x,20,40)
    v,m=measures(51)
    w,r=measures(8)
    return dict(A=v>m,B=(w>r)&(r>=m),C=17*np.minimum(m,r)>=100000000)


def rules(p):
    return filter_orders(p,fall(p,49,51),filters(p),overnight=True)


def checks(k,s):
    result=common_checks(k,s)
    for name in ('base','m50','m100'):
        t=s[name]
        x,u=t['arms'][k],t['arms']['U']
        result[name+'_over']=x['over_buy']+x['over_sell']<u['over_buy']+u['over_sell']
        result[name+'_cash']=x['net']>u['net']
        result[name+'_trades']=2*t['extra'][k]['count']>=t['extra']['U']['count']
    return result
