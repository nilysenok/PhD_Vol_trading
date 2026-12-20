import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.chain=s.setdefault('paid',{})
    state=s.setdefault('windows',{})
    for j in list(p.chain):
        if not p.base[j] or not d['hour_k'][p.day-1,:,j].all():
            del p.chain[j]
    policy='ABCABCDEF'['ABCDEFGIJ'.index(key)]
    result=apply(d,p,policy,state,old,held,fills,trace,entry,recover)
    for j in np.flatnonzero(trace==3):
        at=np.flatnonzero(fills[:,j]<0)[-1]
        p.chain[j]['sold'].append(at)
        if key not in 'DEF':
            assert state.pop(j) is None
    return result


def entry(d,p,key,j,buy,held,fills):
    t,h=divmod(buy,9)
    i=p.day-1
    if not d['fresh'][i,j]:
        return None
    first=p.chain[j]['first'] if j in p.chain else buy
    price=d['hour_o'][t,h,j].round(12)
    initial=d['hour_o'][first//9,first%9,j].round(12)
    last=d['c'][i,j].round(12)
    if key=='A':
        take=t==i and last<price
    elif key=='B':
        mark=price if t==i else d['hour_o'][i,0,j].round(12)
        take=last<mark and (t==i or np.isfinite(d['hour_c'][i,0,j]))
    else:
        take=t<i and d['fresh'][i-1,j] and last<=initial<d['c'][i-1,j].round(12)
        if take:
            values=d['c'][first//9:p.day,j][d['fresh'][first//9:p.day,j]]
            price=values.max().round(12)
    if take:
        rec=p.chain.setdefault(j,dict(first=buy,sold=[]))
        assert not rec['sold'] or rec['sold'][-1]<buy
        return price,initial


def recover(d,p,key,j,sale,level):
    i=p.day-1
    if not d['fresh'][i,j]:
        return False
    sold=p.chain[j]['sold']
    price,initial=level
    cp=d['c'][i,j].round(12)
    if key=='A':
        return not sold and cp>=price
    if key=='C':
        return cp>price
    op=lambda t:d['hour_o'][t//9,t%9,j].round(12)
    if sold and op(sale)<op(sold[-1]):
        price=max(initial,price)
    return cp>=price
