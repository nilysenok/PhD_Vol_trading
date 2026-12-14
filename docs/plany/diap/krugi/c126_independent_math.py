"""Own exact age/price comparisons and fixed-at-source peer cohort."""
from fractions import Fraction
from c126_independent_data import state,quote


def evaluate(prepared,sums,t,quad,strategy,kind,mode,offset,stats):
    r,p,u,d=quad;s=r if mode.startswith('OLD') else p;data=prepared[t]
    source=state(sums,t,s);P=quote(data,s,strategy);U=quote(data,u,strategy,offset);D=quote(data,d,strategy)
    stats.update(s=s.strftime('%Y-%m-%d'),u=u.strftime('%Y-%m-%d'),a=str(source['A']),count=source['n'],P=P.hex(),U=U.hex(),D=D.hex())
    if (source['A']<=0 if kind==1 else source['A']>=0 if kind==2 else source['A']!=0):return 'sign',None
    if kind in (1,2):
        anchor=source['plus' if kind==1 else 'minus'];stats['anchor']=str(anchor)
        bound=Fraction(P) if mode in ('PRICEUP','PRICEDOWN') else anchor
        price=True if mode in ('AGE','SELL') else (Fraction(U)>bound and Fraction(D)>bound) if kind==1 else (Fraction(U)<=bound and Fraction(D)>bound)
        return ('extra' if price else 'price'),anchor
    group=sorted(j for j,b in prepared.items() if j!=t and quote(b,s,strategy) is not None and state(sums,j,s)['A']>0)
    stats['group']=group
    if len(group)<2:return 'group',None
    if any(quote(prepared[j],u,strategy) is None or quote(prepared[j],u,strategy,offset) is None for j in group):return 'incomplete',None
    up=[j for j in group if quote(prepared[j],u,strategy,offset)>quote(prepared[j],s,strategy)];stats['up']=up
    reason='price' if U>P or D<=U else 'breadth' if mode!='LAG' and 2*len(up)<=len(group) else 'extra'
    return reason,Fraction(P)
