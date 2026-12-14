"""Own direct-date exact volume and directional conditions; no source-event filtering."""
from fractions import Fraction


def mass(data,indices):return sum((Fraction(float(data['cols']['volume'][i])) for i in indices),Fraction())


def mechanism(data,p,d,strategy,kind,diagnostic,offset,peers):
    prior=observation_fields(data,p,strategy);now=observation_fields(data,d,strategy)
    a=data['cols'];r=now['row'];rp=prior['row'];cp,cd,od=prior['C'],now['C'],now['O']
    stats=dict(p=p.strftime('%Y-%m-%d'),F=now['F'].hex())
    if kind==1:
        k=3+offset;hit=[int(a['bar'][i]) for i in r[:k] if a['low'][i]<cp]
        sold=mass(data,[i for i in r[:k] if a['low'][i]<cp]);base=mass(data,rp[:k])
        stats.update(B=prior['B'].hex(),W=prior['W'].hex(),hit=hit,sold=str(sold),base=str(base))
        reason='decline' if not(cp<=prior['B'] and cp<prior['O']) else 'reclaim' if not(cd>prior['W'] and cd>od) else 'touch' if not diagnostic and not hit else 'volume' if not diagnostic and 2*sold>=base else 'accepted'
    elif kind==2:
        n=12+3*offset;hit=[int(a['bar'][i]) for i in r[:n] if a['close'][i]<=cp]
        stats.update(prev=prior['F'].hex(),hit=hit)
        reason='leader' if cp<=prior['F'] else 'gap' if od<=cp else 'growth' if cd<=od else 'touch' if not diagnostic and not hit else 'accepted'
    else:
        jp,jd=mass(data,rp[:3]),mass(data,r[:3]);down=[t for t,fall in peers if fall]
        stats.update(now=str(jd),prev=str(jp),all=sorted(t for t,_ in peers),down=sorted(down))
        numerator,denominator=(3,5) if offset==-1 else (3,4) if offset==1 else (2,3)
        reason='level' if cd<=now['F'] else 'growth' if cd<=od else 'volume' if jd<=jp else 'peers' if len(peers)<8 else 'breadth' if not diagnostic and denominator*len(down)<numerator*len(peers) else 'accepted'
    return stats,reason


def observation_fields(data,day,strategy):
    from c125_independent_data import observation
    return observation(data,day,strategy)
