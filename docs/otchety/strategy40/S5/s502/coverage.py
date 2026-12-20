"""Matched actions on actual control fills. No selection using campaign returns."""
from collections import Counter
import math

import pandas as pd

from candidate.agreement import blocked, positions
from candidate.support import Case
from s502.exact import matched
from conditional.schedule05 import address
from r05_adapter import require
from s502.schema import PAIR

CONTROLS = dict(**PAIR, BU='BK', CW='CK')
DENIAL = dict(A={'NO_RELATIVE'},B={'ALWAYS_HIGH','BELOW_RANGE'},C={'NEW_WEAK'},
              BU={'NOT_UPPER'},CW={'NOT_WEAK'})


def layers(facts,idea):
    base=(facts.depth,facts.phase)
    require(facts.depth in range(1,5) and facts.phase in range(-4,5),'unknown stratum')
    if idea=='B':
        require(facts.upper_position in (0,1),'index zone unknown')
        return (*base,facts.upper_position)
    if idea=='C':
        require(facts.width in (0,1),'basket width unknown')
        return (*base,facts.width)
    return base


def common_fill(centre,control,known):
    a,at=centre
    b,bt=control
    require(at is not None and bt is not None and a.known==b.known==known and
            at.vhod==bt.vhod and at.cena_vhoda==bt.cena_vhoda and
            (at.vyhod==bt.vyhod or pd.isna(at.vyhod) and pd.isna(bt.vyhod)), 'different common fill')


def classify(key, result, idea, actual, base, busy):
    """Reasons are disjoint. A missing control never creates a denied observation."""
    d,p=key
    f=result.facts
    a,b=result.decisions[idea],result.decisions[CONTROLS[idea]]
    identity=(p,d.isoformat(),False)
    ok=a.status=='ELIGIBLE'
    require(ok==(identity in actual) and (b.status=='ELIGIBLE')==(identity in base),'rights mismatch')
    if b.status!='ELIGIBLE':
        require(not ok,'centre outside control')
        return 'BASE_'+b.status,None
    known=pd.Timestamp(address(d,f.t+1))
    source,trade=base[identity]
    require(source.known==known and a.k==b.k==f.t and
            b.target in (f.t+2,f.t+3),'opportunity time')
    if trade is None:
        return 'CONTROL_'+source.result,None
    if blocked(busy,p,known):
        return 'PRIOR_POSITION',None
    if ok:
        offer,fill=actual[identity]
        if fill is None:
            return 'CENTRE_'+offer.result,None
        common_fill(actual[identity],base[identity],known)
    else:
        require(a.status in DENIAL[idea],'unexplained refusal')
    if idea=='A':
        require((f.can_pass if ok else f.can_fail) and not (f.automatic and f.can_fail),
                'unreachable observation')
        if f.automatic:
            return 'AUTOMATIC',None
        if not (f.can_pass and f.can_fail):
            return 'GRID_SINGLE_SIDE',None
    sample=Case(d.isoformat(),p,f.t,layers(f,idea),ok,float(trade.rezultat))
    return 'ACCEPT' if ok else a.status,sample


def compare(signals, idea, centre, control, combined=False):
    require(idea in CONTROLS,'unknown idea')
    books,held=positions(centre)
    orders,_=positions(control)
    out={}
    for part in ('R1','R2'):
        cases,restricted,excluded=[],[],[]
        counts=Counter()
        group=Counter()
        for key,result in signals.items():
            d,p=key
            if (part=='R1')!=(d.year<=2018):
                continue
            why,sample=classify(key,result,idea,books,orders,held)
            counts[why]+=1
            if sample:
                cases.append(sample)
                if idea=='B' and why!='BELOW_RANGE':
                    restricted.append(sample)
                if idea=='C':
                    group[result.facts.common]+=1
            if why in ('AUTOMATIC','GRID_SINGLE_SIDE'):
                excluded.append(orders[p,d.isoformat(),False][1].rezultat)
        record=dict(coverage=matched(cases),flow=dict(counts),structural_net=math.fsum(excluded)/17,
                    always_high=matched(restricted) if idea=='B' else None,intersections=dict(group))
        if combined:
            changes={'gain':[],'loss':[]}
            for k in books.keys()|orders.keys():
                if (part=='R1')!=(k[1]<'2019-01-01'):
                    continue
                ac=books.get(k,(None,None))[1]
                co=orders.get(k,(None,None))[1]
                if (ac is None)!=(co is None):
                    changes['gain' if ac is not None else 'loss'].append(k)
                elif ac is not None:
                    require(ac.vhod==co.vhod,'different same-day route')
            shape={k:dict(n=len(v),dates=len({x[1] for x in v}),tickers=len({x[0] for x in v}))
                   for k,v in changes.items()}
            record['changes']=shape
            record['replacement']=all(x['dates']>=20 and x['tickers']>=5 for x in shape.values())
        out[part]=record
    return out


def head_to_head(signals, books, left, right, prefix=''):
    """Both primary controls must have been bought in a comparable state at this timestamp."""
    require(left!=right and {left,right}<=set(PAIR) and prefix in ('','E_'), 'comparison')
    source={name:positions(books[prefix+name]) for name in (left,right,PAIR[left],PAIR[right])}
    observations={'R1':[],'R2':[]}
    flow={r:Counter() for r in observations}
    for key,value in signals.items():
        d,p=key
        part='R1' if d.year<2019 else 'R2'
        pairs=[]
        for idea in (left,right):
            log,held=source[idea]
            control,_=source[PAIR[idea]]
            why,sample=classify(key,value,idea,log,control,held)
            pairs.append(sample)
        x,y=pairs
        if x is None or y is None:
            flow[part]['INCOMPARABLE']+=1
        elif x.allowed==y.allowed:
            flow[part]['BOTH' if x.allowed else 'NEITHER']+=1
        else:
            require(abs(x.money-y.money)<=2e-12 and x.layers[:2]==y.layers[:2],'control actions differ')
            # Keep each market condition's additional level in the common support.
            layer=(*x.layers,*y.layers[2:])
            observations[part].append(Case(x.date,p,x.slot,layer,x.allowed,x.money))
            flow[part]['LEFT' if x.allowed else 'RIGHT']+=1
    return {r:dict(coverage=matched(cases),flow=dict(flow[r])) for r,cases in observations.items()}
