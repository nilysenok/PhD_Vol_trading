import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.log=s.setdefault('log',{})
    new=act(d,p,key,s,old,held,fills,why,trigger,ready)
    if new is not None and new!=old:
        for j in p.pending:
            start=9*p.day
            valid=[a for a in range(start-3,start) if p.orders[a,j]==1 and
                   a+int(a%9<8)+d['entry_delay']>=start]
            assert len(valid)==1
            p.log.setdefault(j,{})[p.day]=valid[0]
    return new


def trigger(d,p,kind,j,at,held,fills):
    t=p.day-1
    start,h=divmod(at,9)
    if not d['fresh'][t,j] or (kind!='C' and t!=start):
        return None
    paid=np.round(d['hour_o'][start,h,j],12)
    value=np.round(d['c'][t,j],12)
    if value>=paid:
        return None
    prior=sorted(a for a in p.log.get(j,{}).values() if a<at and not (fills[a:at,j]<0).any())
    if kind=='C':
        if start<t and not prior and any(z!=j and t in v for z,v in p.log.items()):
            return max(np.round(d['c'][r,j],12) for r in range(start,p.day) if d['fresh'][r,j])
    elif prior:
        def q(a):
            return np.round(d['hour_c'][a//9,a%9,j],12)
        latest=np.nonzero(p.orders[:at,j]>0)[0][-1]
        assert latest+d['entry_delay']+int(latest%9!=8)==at
        if kind=='A' and value<q(prior[0])<paid:
            return q(prior[0])
        if kind=='B' and paid<q(prior[-1]) and q(latest)>value:
            return q(latest)


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if not d['fresh'][t,j]:
        return False
    c=np.round(d['c'][t,j],12)
    return mark<=c if kind=='A' else mark<c
