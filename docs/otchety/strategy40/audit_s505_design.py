"""Arithmetic of the S5-05 paper design. No market data or order simulator."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import inf, nextafter
import subprocess

from audit_c131 import HERE, demand

PINS = {
    'CARD05':'9dde8d3589d2045e361aaf71e86ecdeed13c862d69aa563bfa8a8971eb88aeee',
    'POWER05':'3283379b331be3cbc024add491c562238b14adaf51c64738a207c20b55352598',
    'CONTRAST05':'51dc0fac3d7b02b7e272db7e2bce8253aedad1ee05f46f8e5bfe3865e499a260',
}


def cases():
    states=set()
    for x,p,w in product(('X','Y'),(99,98.75),(100.9375,100.75)):
        activation=100 if x=='X' else 100.125
        demand((activation>100)==(x=='Y'),'activation')
        closes=[activation,100,100,p,100,100,100]
        demand(max(closes)<=100.375<w and 100.625<w,'peak')
        for raw in (w,nextafter(w,inf)):
            depth=100*(Fraction(str(raw))-100)
            demand(50<depth<=100,'record on the same depth class')
        d=min(closes)<99
        j=100.875>w
        states.add((x,d,j))
    demand(len(states)==8,'states')
    swaps=[(99.5,99.875),(100.375,100.125)]
    demand([(z>v,z>100) for v,z in swaps]==[(True,False),(False,True)],'replacement')
    return len(states)


def rotation(n):
    cells=defaultdict(list)
    for i,c in product(range(17),range(2)):
        year=(i+c)%n
        for tag in range(14):
            stock=(i+tag)%17
            cells[tag,stock].append((year,i,c))
    demand(len(cells)==14*17 and all(len({y for y,i,c in v})==2 for v in cells.values()),'assignment')
    minima=[]
    for removed in range(n):
        survivors=Counter()
        for (tag,stock),dates in cells.items():
            kept=[e for e in dates if e[0]!=removed]
            demand(kept,'empty category after omitting a year')
            survivors[tag]+=len(kept)
        minima.append(min(survivors.values()))
    return min(minima)


def verify():
    for k,v in PINS.items():
        path='236142591:docs/otchety/strategy40/S5/'+k+'.md'
        demand(sha256(subprocess.check_output(['git','show',path],cwd=HERE)).hexdigest()==v,k)
    days=[rotation(n) for n in (4,3)]
    demand(days==[25,22],'minimum date count per label and time')
    # Non-additivity of two filters, in bp on the same four groups.
    m00,m10,m01,m11=0,4,5,6
    effects=m11-m10,m11-m01,m11-m10-m01+m00
    demand(effects==(2,1,-3),'interaction and marginal effects')
    return dict(cases=cases(),days=days,effects=effects,history=0)


if __name__=='__main__':
    print(verify())
