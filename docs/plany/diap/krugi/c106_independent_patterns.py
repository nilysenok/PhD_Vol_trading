"""Own C106 structural predicates and causal confirmation stream."""
import numpy as np
from c104_independent_patterns import extrema


def compress(sequence,item):
    next_ = [dict(x) for x in sequence]
    if not next_ or next_[-1]['kind'] != item['kind']:
        next_.append(dict(item))
    elif ((item['kind']=='low' and item['value']<next_[-1]['value'])
          or (item['kind']=='high' and item['value']>next_[-1]['value'])):
        next_[-1] = dict(item)
    return next_


def ihs(sequence,strategy,P=None,S1=None,vwap=None,positive_count=None):
    last = sequence[-5:]
    if [x['kind'] for x in last] != ['low','high','low','high','low']:
        return None
    left,high1,head,high2,right = [float(x['value']) for x in last]
    if not np.isfinite([left,high1,head,high2,right]).all() or min(left,high1,head,high2,right)<=0:
        return None
    u,v = (left+right)/2,(high1+high2)/2
    symmetric = all(abs(x-u)<=.015*u for x in (left,right)) and all(abs(x-v)<=.015*v for x in (high1,high2))
    if not (head<left and head<right and symmetric):
        return None
    barrier = max(high1,high2)
    if strategy=='S5':
        if not (np.isfinite(P) and np.isfinite(S1) and P>0 and S1>0 and head<S1<=min(left,right) and barrier<P):
            return None
        target = P
    else:
        center = last[2]['center_bar']
        target = vwap[center]
        if positive_count[center]<6 or not np.isfinite(target) or barrier>=target:
            return None
    return dict(B=barrier,stop=head,target=float(target),pattern=[dict(x) for x in last])


def confirmations(context,m=2):
    return extrema(context['bars'],m,standard=False)
