"""Exact integer counts by convolution for outward-rounded cyclic block increments."""
from collections import Counter
from fractions import Fraction
from math import ceil,floor


def count(values,draws):
    counts = Counter(values)
    size = len(values)**draws
    # Wider than the maximum possible coefficient, including each intermediate power.
    width = (size.bit_length()+7)//8
    low,high = min(values),max(values)
    initial = b''.join(counts[k].to_bytes(width,'little') for k in range(low,high+1))
    power = int.from_bytes(initial,'little')**draws
    length = (high-low)*draws+1
    packed = power.to_bytes(length*width,'little')
    bins = [int.from_bytes(packed[t:t+width],'little') for t in range(0,len(packed),width)]
    assert sum(bins)==size
    total = sum(bins[:max(0,1-low*draws)])
    return total,size


def bounds(series,active,scale=100):
    n = len(series)
    assert n in (48,36) and len(active)==n and max(map(abs,series))<=100
    xs = [Fraction.from_float(float(v)) if a else Fraction(0) for v,a in zip(series,active)]
    groups = [tuple((i+h)%n for h in range(3)) for i in range(n)]
    blocks = [sum(xs[t] for t in g) for g in groups]
    shift = [Fraction(1,10**10) if any(xs[t] for t in g) else Fraction(0) for g in groups]
    upper = [ceil((v+e)*scale) for v,e in zip(blocks,shift)]
    lower = [floor((v-e)*scale) for v,e in zip(blocks,shift)]
    lo,ways = count(upper,n//3)
    hi,check = count(lower,n//3)
    assert ways==check and 0<=lo<=hi<=ways
    highest = sorted(xs,reverse=True)
    stats = dict(starts=n,draws=n//3,active=sum(active),positive=sum(x>0 for x in xs),
                 negative=sum(x<0 for x in xs),total=float(sum(xs)),
                 omit1=float(sum(highest[1:])),omit2=float(sum(highest[2:])),
                 emptyblocks=sum(not any(active[t] for t in g) for g in groups),
                 nonpositive=sum(v<=0 for v in blocks),low=lo,high=hi,ways=ways)
    stats['phase_negative'] = [sum(v<=0 for v in blocks[i::3]) for i in range(3)]
    stats['phase_active'] = [sum(any(active[t] for t in g) for g in groups[i::3])
                             for i in range(3)]
    return stats


def union(a,b):
    total = a['ways']*b['ways']
    def joint(k):
        return total-(a['ways']-a[k])*(b['ways']-b[k])
    return dict(low=joint('low'),high=joint('high'),ways=total)
