"""Cross-book posting evidence without changing control amounts or matching strata."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
import pandas as pd
import numpy as np
from candidate.agreement import positions,blocked
from candidate.support import Case
from capital05_money import WEIGHT
from conditional.schedule05 import address
from r05_adapter import require
from s502.coverage import common_fill
from s504.coverage import matched,letters,layers,eligible,BASE,EXTRAS,LABELS
from s504.prefix import campaigns,compare,split
from s504.schema import DAY


@dataclass(frozen=True)
class Evidence:
    proof: dict
    local: dict


@dataclass(frozen=True)
class Observation(Case):
    fresh: float
    exact: Q


def postings(frame,trades):
    proof=campaigns(frame,trades)
    local={}
    for p,bars in frame.groupby('ticker',sort=False):
        data=split(bars)
        edges=data[:,0]-data[:,1]
        stamp=pd.DatetimeIndex(bars.vremya)
        starts=np.flatnonzero(edges>0)
        ends=np.append(np.flatnonzero(edges<0),len(bars)-1)
        for i,j in zip(starts,ends):
            k=p,stamp[i]
            money=data[i:j+1,-1]
            local[k]=float(np.cumsum(money)[-1])
            require(Q.from_float(local[k])==proof[k].exact or
                    abs(Q.from_float(local[k])-proof[k].exact)<=Q(2,10**12),'isolated accumulation')
    require(local.keys()==proof.keys(),'isolated trade keys')
    return Evidence(proof,local)


def sign(q):
    return int(q>0)-int(q<0)


def ratio(q):
    return [str(q.numerator),str(q.denominator)]


def effect(rows):
    primary=matched(rows)
    if not primary['weight']:
        return dict(primary,fresh=None,exact=None,exact_sign=None,fresh_sign=None,
                    prefix=None,within=None,agreement=None)
    counts=defaultdict(lambda:[0,0])
    for q in rows:
        counts[q.stratum][int(q.allowed)]+=1
    mass=sum(min(v) for v in counts.values())
    require(mass==primary['weight'],'matched mass')
    groups=[[Q(),Q(),Q()] for _ in range(2)]
    for q in rows:
        i=int(q.allowed)
        n=counts[q.stratum]
        if all(n):
            factor=Q(min(n),n[i]*mass)/Q.from_float(WEIGHT)
            for col,value in enumerate((Q.from_float(q.money),Q.from_float(q.fresh),q.exact)):
                groups[i][col]+=value*factor
    main,fresh,exact=[y-x for x,y in zip(*groups)]
    require(primary['ratio']==ratio(main) and primary['sign']==sign(main),'wrong control')
    return dict(primary,fresh=ratio(fresh),exact=ratio(exact),exact_sign=sign(exact),
                fresh_sign=sign(fresh),prefix=[ratio(x-y) for x,y,z in groups],
                within=[ratio(y-z) for x,y,z in groups],
                agreement=sign(main)==sign(fresh)==sign(exact))


def tied(trace,trade):
    key=trade.ticker,trade.vhod
    witness=trace.proof[key]
    require(witness.result.hex()==float(trade.rezultat).hex(),'unbound trade')
    return key,witness


def sample(key,result,label,books,proof):
    d,p=key
    base=BASE[EXTRAS.get(label,label)]
    active=letters(label)
    frames=(base,*active)
    ident=p,d.isoformat(),False
    dec=result.decisions
    f=result.facts
    for name in frames:
        require((ident in books[name][0])==(dec[name].status=='ELIGIBLE'),'decision mismatch')
    if dec[base].status!='ELIGIBLE':
        require(all(dec[k].status!='ELIGIBLE' for k in frames),'centre outside base')
        return 'BASE_'+dec[base].status,None
    when=pd.Timestamp(address(d,f.t+1))
    row=books[base][0][ident]
    require(row[0].known==when and dec[base].target in (f.t+2,f.t+3) and
            row[0].target==address(d,dec[base].target),'control time')
    if row[1] is None:
        return 'CONTROL_'+row[0].result,None
    denied=eligible(f,label)
    if denied:
        return denied,None
    yes=[dec[k].status=='ELIGIBLE' for k in active]
    if len(yes)==2 and yes[0]==yes[1]:
        return 'BOTH' if yes[0] else 'NEITHER',None
    k,control=tied(proof[base],row[1])
    for name,on in zip(active,yes):
        if blocked(books[name][1],p,when):
            return 'PRIOR_'+name,None
        if on:
            other=books[name][0][ident]
            require(other[1] is not None and other[0].target==row[0].target,'unexplained missed fill')
            common_fill(other,row,when)
            k2,selected=tied(proof[name],other[1])
            require(k==k2,'shifted trade')
            compare({k:control},{k:selected},True)
    return ('ACCEPT' if yes[0] else 'EXCLUDE'),Observation(
        d.isoformat(),p,f.t,layers(f,label),yes[0],float(row[1].rezultat),proof[base].local[k],control.exact)


def partition(signals,books,traces):
    entries={k:positions(v) for k,v in books.items()}
    for prefix in ('','E_'):
        scope={k:entries[prefix+k] for k in DAY}
        proof={k:traces[prefix+k] for k in DAY}
        for part in ('R1','R2'):
            parts={k:[] for k in LABELS}
            flows={k:Counter() for k in LABELS}
            for key,signal in signals.items():
                if (key[0].year<=2018)!=(part=='R1'):
                    continue
                if not signal.facts.t:
                    for label in LABELS:
                        flows[label]['BASE_NO_EVENT']+=1
                    continue
                for label in LABELS:
                    reason,row=sample(key,signal,label,scope,proof)
                    flows[label][reason]+=1
                    if row is not None:
                        parts[label].append(row)
            yield prefix,part,parts,flows


def evaluate(signals,books,traces):
    results={}
    for prefix,part,parts,flows in partition(signals,books,traces):
        for label in LABELS:
            results[prefix+label+'_'+part]=dict(flow=dict(flows[label]),**effect(parts[label]))
    require(len(results)==100,'incomplete conditional coverage')
    return results
