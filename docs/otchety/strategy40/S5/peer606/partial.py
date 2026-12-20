"""Partial mass of a predicate inside matched cells. All extrema are exact rationals."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import fsum, nextafter, inf

from .invariants import natural, require
from .periods import number
from .selection import optional
from .universe import D_KEYS, BANDS, STAGES

ORDINARY=(('free','blocked'),('O_lt_P','O_eq_P','O_gt_P'),('inside','outside'))


def extremes(cell_counts,n):
    """Minimum/maximum possible weight of n observations on one kept side."""
    choices = []
    for total,weight in cell_counts:
        require(type(total) is int and type(weight) is int and total>=weight>=0 and total>0,
                'cell size',total,weight)
        if weight:
            choices.append((Fraction(weight,total),total))
    require(type(n) is int and 0<=n<=sum(x for _,x in choices),'impossible tag size',n)
    def cost(order):
        remain=n
        total=Fraction()
        for price,size in order:
            take=min(remain,size)
            total+=price*take
            remain-=take
        require(not remain,'invalid count')
        return total
    choices.sort()
    return cost(choices),cost(reversed(choices))


def group(row,base,stage,cells,check,key):
    sizes={}
    for k in ('buys','dates','papers'):
        sizes[k]=natural(row[k])
        require(sizes[k]<=natural(base[k]),key,k)
    n=sizes['buys']
    require(max(sizes['dates'],sizes['papers'])<=n,key,'counts')
    if stage=='weighted':
        value=number(row['mass'])
        require(value>=0,key,'negative weight')
        lo,hi=extremes(cells,n)
        if lo==hi:
            require(value==float(lo),key,'fixed mass',value,lo)
        else:
            require(float(lo)<=value<=float(hi),key,lo,value,hi)
        require(value<=natural(base['mass']),key,'mass bound')
    else:
        value=natural(row['mass'])
        require(value==n<=natural(base['mass']),key,'unweighted')
    net=optional(number,row['net'])
    require(bool(value)==(net is not None),key,'missing tag mean')
    return n,value,net


def rounds_to_total(values, total):
    """Can exact masses rounded once to these binary64 numbers sum to this integer?"""
    low,high=Fraction(),Fraction()
    left_ok=right_ok=True
    for v in values:
        if v==0 or type(v) is int:
            low+=int(v)
            high+=int(v)
            continue
        x=Fraction.from_float(float(v))
        lo=(x+Fraction.from_float(nextafter(float(v),-inf)))/2
        hi=(x+Fraction.from_float(nextafter(float(v),inf)))/2
        low+=lo
        high+=hi
        left_ok &= float(lo)==v
        right_ok &= float(hi)==v
    return (low<total or (low==total and left_ok)) and (
        high>total or (high==total and right_ok))


def partition(rows,base,parts,check,key):
    """Disjoint labels exhaust entries and mass, dates and tickers may overlap."""
    for tags in parts:
        data=[rows[t] for t in tags if t in rows]
        require(sum(b for b,_,_ in data)==natural(base['buys']), key,tags,'exhaustiveness')
        total=natural(base['mass'])
        require(rounds_to_total([w for _,w,_ in data],total),key,tags,'rounded weights')
        if total:
            x=fsum(w*v for _,w,v in data if w)/total
            check.close(x,number(base['net']),(key,tags,'net'))


def verify(d,check):
    rules=defaultdict(list)
    for (a,b,part,side,_,_),row in d['strata'].items():
        rules[a,b,part,side].append((natural(row['n']),natural(row['weight'])))
    groups=defaultdict(dict)
    counts={'fractional':0,'partitions':0,'rows':0}
    for key,row in d['boundaries'].items():
        require(key[:3] in D_KEYS and key[3] in BANDS and key[4] in STAGES,key)
        base=d['means'][key[:5]]
        observed=group(row,base,key[4],rules[key[:4]],check,key)
        groups[key[:5]][key[-1]]=observed
        counts['fractional']+=int(observed[1]%1!=0)
        counts['rows']+=1
    for triple,side,stage in product(D_KEYS,BANDS,STAGES):
        key=(*triple,side,stage)
        base=d['means'][key]
        extra=(('earlier','j8'),) if triple[0][-1]=='B' else ()
        partition(groups[key],base,ORDINARY+extra,check,key)
        counts['partitions']+=len(ORDINARY)+len(extra)
    return counts
