"""Identifiability checks for end-of-day net volumes. Invented executions only."""
from collections import defaultdict
from fractions import Fraction


def totals(tape):
    """One unit of volume per share traded once. No account data or market input."""
    qty, cash = defaultdict(int), defaultdict(int)
    vol=turnover=0
    for buy,sell,n,px in tape:
        if buy==sell or any(type(v) is not int or v<=0 for v in (n,px)):
            raise ValueError('trade')
        for person,sign in ((buy,1),(sell,-1)):
            qty[person]+=sign*n
            cash[person]+=sign*n*px
        vol+=n
        turnover+=n*px
    if not vol or sum(qty.values()) or sum(cash.values()):
        raise ValueError('balance')
    # One deterministic tie rule for examples only. No assumption about MOEX ties.
    top=sorted(qty,key=lambda k:(-abs(qty[k]),k))
    p,pv=[[sum(book[i] for i in top[:n]) for n in (30,70,100)] for book in (qty,cash)]
    oi=sum(map(abs,qty.values()))
    return dict(p=p,pv=pv,vol=vol,oi=oi,turnover=turnover,matched=vol-oi//2)


def split(p):
    p30,p70,p100=p
    return (p30,p70-p30,p100-p70,-p100)


def validate(p,oi,vol):
    """Necessary conditions only. Assumes complete coverage of the same share trades."""
    if len(p)!=3 or any(type(n) is not int for n in (*p,oi,vol)):
        raise ValueError('three integer totals required')
    pieces=split(p)
    if vol<=0 or oi%2 or not sum(map(abs,pieces))<=oi<=2*vol:
        raise ValueError('incompatible aggregate')
    return dict(bands=pieces,inventory=Fraction(oi,2*vol),matched=vol-oi//2)


def example():
    # The same public price/size tape in all cases. One share, buyer initiates each trade.
    for name in ('accumulation','distribution','round_trips'):
        deals=[]
        for i in range(300):
            x,y=i//10,30+i
            buy,sell={'accumulation':(x,y),'distribution':(y,x),
                      'round_trips':(i,(i+1)%300)}[name]
            deals.append((buy,sell,1,99+i%3))
        yield name,deals


if __name__=='__main__':
    for name,deals in example():
        a=totals(deals)
        print(name,a['p'],a['oi'],validate(a['p'],a['oi'],a['vol']))
