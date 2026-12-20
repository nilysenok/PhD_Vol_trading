"""Paired false groups with unchanged donor counts. Symbols are abstract labels."""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product


def design(left,right):
    a,b=tuple(left),tuple(right)
    size=len(a)
    if size!=len(b) or size<2 or len(set(a+b))!=2*size:
        raise ValueError('two disjoint equal groups of at least two')
    mate=dict(zip(a+b,b+a))
    real={i:tuple(j for j in g if j!=i) for g in (a,b) for i in g}
    placebo={i:tuple(mate[j] for j in peers) for i,peers in real.items()}
    return real,placebo,mate


def contrasts(values,real,placebo):
    if set(values)!=set(real) or set(values)!=set(placebo):
        raise ValueError('complete aligned slice required')
    def avg(peers):
        return sum(Fraction(values[j]) for j in peers)/len(peers)
    return {i:avg(real[i])-avg(placebo[i]) for i in values}


def verify(size):
    a=tuple(range(size))
    b=tuple(range(size,2*size))
    patterns=set()
    n=0
    for other in permutations(b):
        real,control,mate=design(a,other)
        patterns.add(tuple(frozenset(control[i]) for i in a+b))
        for p in (real,control):
            if Counter(j for peers in p.values() for j in peers)!=Counter({i:size-1 for i in a+b}):
                raise ValueError('unbalanced')
            if not all(i not in p[i] and all(i in p[j] for j in p[i]) for i in a+b):
                raise ValueError('asymmetric')
        for vals in product((-1,0,1),repeat=2*size):
            d=contrasts(dict(zip(a+b,vals)),real,control)
            if any(d[i]+d[mate[i]] for i in a):
                raise ValueError('paired sums')
            n+=1
    return len(patterns),n


if __name__=='__main__':
    print(verify(2),verify(3))
