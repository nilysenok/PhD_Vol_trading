"""One-hour subsets. An unchanged order must be identical through liquidation."""
from decimal import Decimal
import numpy as np
from .orders import source,install,parts,compare,coverage,FILES as OLD,VARIABLE
from .rules301 import GROUPS,PAIRS
FILES=(*OLD,'rules301.py')
MATCH=False


def accept(p,i,j,h):
    y=p.close[i,j]
    last=y[h+5]
    earlier=y[1:h+5].min()
    prev=p.close[i-1,j,45]
    old=p.close[i-26,j,45]
    a=np.isfinite(last+earlier)
    b=np.isfinite(prev+old+last+y[h-1])
    c=np.isfinite(p.open[i,j,h]+p.open[i,j,h+3]+y[h+2]+last)
    def retained():
        x,q,t,r=[Decimal(str(v)) for v in (last,prev,y[h-1],old)]
        return x*q>t*r if q>r else x>t
    down=y[h+2]<p.open[i,j,h] and last<p.open[i,j,h+3]
    return (a and last>=earlier,b and retained(),c and not down),(a,b,c)


def select(p,test):
    src,h=source(p)
    p.enough={k:np.zeros_like(src.signal) for k in 'ABC'}
    mask={k:np.zeros_like(src.signal) for k in 'ABC'}
    for i,j in zip(*np.where(src.signal)):
        allow,valid=test(p,i,j,h[i,j])
        for k,r,v in zip('ABC',allow,valid):
            mask[k][i,j]=r
            p.enough[k][i,j]=v
    return install(p,src,dict(A=h+6,B=h+6,C=h+6,D=h,T=h,U=h+6),mask)


def rules(p):
    return select(p,accept)


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    u=b['U']
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        assert np.array_equal(x[yes],u[yes])
        left=~yes&(u['q']>0)
        assert x['net'].sum()-u['net'].sum()==-u['net'][left].sum()
        extra[k].update(original=compare(p,x,b['T'],cfg),comparison=extra[k]['scaled'],
                        hours=[0]*5+[(x['status']!='filter').sum()],
                        incomplete=(~p.enough[k][x['day']+p.first,x['j']]).sum(),
                        lost_debit=u['debit'][left].sum()/100,
                        lost_turn=(u['debit'][left]+u['credit'][left]).sum()/100)
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(immediate=min(np.subtract(t['arms'][k]['halves'],t['arms']['T']['halves']))>0,
                initial=min(z['original']['scaled'])>0,scaled=min(z['comparison'])>0)


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'DTU') and min(t['paired'])>=20 and min(t['extra_right'])>=10
