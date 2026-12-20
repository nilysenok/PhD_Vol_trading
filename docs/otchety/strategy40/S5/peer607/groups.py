"""Cross-check paired observations using only summaries of observed strata."""
from fractions import Fraction as Q
import math
from .ledger import ACTIVE,integer,limits,masses,numeric

SIDES=('left','right')
STAGES=('before','kept','weighted')
FIELDS=('width','location','jump','w_position','entry_H2','entry_C14')
MONEY=('net','move')


def close(raw,expected,field):
    if expected is None:
        assert raw==''
        return
    x=float(numeric(raw))
    tolerance=2e-8 if field in MONEY else 2e-12
    assert math.isfinite(x) and abs(x-float(expected))<=tolerance


def year_bound(part,total,weights):
    """Sum min(counts without a year) <= min(sums over exclusions)."""
    assert type(total) is int and total>=0
    assert set(weights)==set(ACTIVE[part])
    assert all(type(z) is int and 0<=z<=total for z in weights.values())
    top=(len(ACTIVE[part])-1)*total
    assert sum(weights.values())<=top
    return top-sum(weights.values())


def labeled(counts,weights,side,stage,number,raw):
    assert stage in STAGES and side in SIDES
    assert type(number) is int and number>=0
    before=stage=='before'
    count=sum(n for (t,b,s),n in counts.items() if s==side and (before or weights[t,b]))
    assert number<=count
    if stage=='weighted':
        lo,hi=limits(counts,weights,side,number)
        expected=float(numeric(raw))
        assert float(lo)<=expected<=float(hi)
    else:
        assert integer(raw)==number


def reconstruct(rows,tickers):
    """Compute each mean, number of purchases and mass at all three stages."""
    detail={}
    for r in rows:
        t,b,s=k=r['ticker'],integer(r['band']),r['side']
        assert t in tickers and s in SIDES and k not in detail
        detail[k]=r
    counts={k:integer(r['n']) for k,r in detail.items()}
    w=masses(counts)
    for (t,b,s),r in detail.items():
        assert integer(r['weight'])==w[t,b]
    phases={}
    for side in SIDES:
        whole={k:n for k,n in counts.items() if k[2]==side}
        kept={k:n for k,n in whole.items() if w[k[:2]]}
        weighted={k:w[k[:2]] for k in kept}
        for stage,source in zip(STAGES,(whole,kept,weighted)):
            group=dict(papers=len({k[0] for k in source}),
                       buys=sum(counts[k] for k in source),mass=sum(source.values()))
            for field in MONEY+FIELDS:
                group[field]=None
                if source:
                    total=sum(n*Q(numeric(detail[k][field])) for k,n in source.items())
                    group[field]=total/group['mass']
            phases[side,stage]=group
        assert phases[side,'weighted']['mass']==sum(w.values())
    return phases,counts,w
