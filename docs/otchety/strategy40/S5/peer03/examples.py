"""Artificial S6-03 counterexamples on exact fractions. No price readers or strategy calls."""
from collections import defaultdict
from fractions import Fraction as Q


def inside(x):
    return 100<=x<=104


def averages(bars):
    weighted,prices,size=0,0,0
    z=[]
    for i,(high,low,close,v) in enumerate(bars,1):
        assert v>0 and high>=close>=low>0
        price=(Q(high)+Q(low)+Q(close))/3
        weighted+=price*v
        prices+=price
        size+=v
        z.append((weighted/size,prices/i))
    return z


def difference(rows):
    by=defaultdict(lambda:([],[]))
    for day,ticker,group,side,amount in rows:
        by[ticker,group][side].append((day,ticker,Q(amount)))
    active=[(min(len(a),len(b)),a,b) for a,b in by.values() if a and b]
    size=sum(m for m,a,b in active)
    def mean(x):
        return sum(q[2] for q in x)/len(x)
    def support(k):
        used=[item for v in active for item in v[k]]
        return len({d for d,_,_ in used}),len({p for _,p,_ in used})
    if not size:
        return None
    d=sum(m*(mean(a)-mean(b)) for m,a,b in active)/size
    return d,size,support(1),support(2)


def main():
    x=Q(201,2)
    a=averages([(99,99,99,10),(129,x,x,1)])[-1]
    b=averages([(99,99,99,1),(120,x,x,4)])[-1]
    assert a==(100,Q(209,2)) and b==(Q(527,5),103)
    assert inside(a[0]) and not inside(a[1]) and inside(b[1]) and not inside(b[0])
    assert (x-100)/4==Q(1,8)
    jump=averages([(99,99,99,1),(110,110,110,1),(x,x,x,1)])
    assert [q[0] for q in jump]==[99,Q(209,2),Q(619,6)]
    assert [inside(q[1]) for q in jump]==[False,False,True]
    print('upper disagreement',a,b,'jump',jump)
    # Net expressed directly in bps. All observations can be in one part.
    rows=[]
    for p in range(5):
        for c,n,m,left,right in [(0,9,1,-9,-10),(1,1,9,2,1)]:
            for side,(length,amount) in enumerate(((n,left),(m,right))):
                for i in range(length):
                    rows.append((100*p+20*c+10*side+i,p,c,side,amount))
    assert difference(rows)==(1,10,(50,5),(50,5))
    raw=sum((-1)**s*q for _,_,_,s,q in rows)/50
    assert raw==-7.8
    assert difference([(d,p,c+2*s,s,q) for d,p,c,s,q in rows]) is None
    assert difference([r for r in rows if r[1]!=0])==(1,8,(40,4),(40,4))
    assert difference([r for r in rows if r[0]!=10])==(1,9,(41,5),(49,5))
    print('matched and pooled, bp',difference(rows),raw)


if __name__=='__main__':
    main()
