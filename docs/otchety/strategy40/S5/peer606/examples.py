"""Independent finite examples. Reads only the three pinned method texts in Git."""
import hashlib
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import inf, nextafter
from pathlib import Path
import subprocess

VERSION='3acb0780d'
PINS={"CARD06.md":"e7ba23842b15d37a4999f556dd8ade5fbf2ea20925db8787496f72b92bd28649","CONTRAST06.md":"e91d0e02097c39e13d36798d3b33127090facc9b633d864fc5eadbef5cea9baf","POWER06.md":"2cc5be632895f2bb7a9bb9877dea967a53c6154a3ea80a167a47b0a6dfac98eb"}
L,U,P=map(Q,(99,101,100.5))
DEFINITIONS={'A':('Q','Z','AD','T'),'B':('Q','T','RH','Z','BZ'),'C':('Q','CP','CF','CU','T')}
D={'A':('Z','AD'),'B':('RH','BZ'),'C':('CF','CU')}
AUX=(('RH','T'),('AD','Z'),('BZ','RH'),('BZ','Z'),('CF','CP'),('CU','CF'))


def verify_texts():
    for name,pin in PINS.items():
        path='docs/otchety/strategy40/S6/'+name
        doc=subprocess.check_output(['git','show',VERSION+':'+path],cwd=Path(__file__).parent)
        assert hashlib.sha256(doc).hexdigest()==pin
        assert doc.decode().strip()


def flat(value):
    return (value,)*4


def make(a,b,c):
    x=99.5 if a else 98.5
    y=100.625 if b else 101.25
    z=98 if c else 100.625
    return [(100,100,2*x-100,x),(x,100,2*x-100,x),(98.5,100,97,98.5),
            flat(y),flat(z),*([flat(100.625)]*3),flat(100.75)]


def patterns():
    all8=[make(*bits) for bits in product([0,1],repeat=3)]
    p=all8[-1]
    other=[{0:(100,102,97,99.5)},{2:flat(99.5)},{8:flat(101.25)},{0:(100.5,100.5,98.5,99.5)},
           {i:flat(100) for i in range(3,8)},{3:flat(100),4:flat(100),5:flat(100),7:flat(98)},
           {i:flat(98) for i in range(3,9)},{3:flat(101)},{4:(100.625,113.75,100.625,100.625)}]
    return all8+[[changes.get(i,v) for i,v in enumerate(p)] for changes in other]


def marks(bars):
    assert len(bars)==9
    o,h,l,c=map(list,zip(*(map(Q,row) for row in bars)))
    assert all(0<a<=min(x,y)<=max(x,y)<=b for x,b,a,y in zip(o,h,l,c))
    H,F=max(h[:3]),min(l[:3])
    assert H>F
    w=[sum(h[:i]+l[:i]+c[:i])/(3*i) for i in range(1,10)]
    zone=lambda v:L<v<U
    def first(start,end,test):
        if start is not None:
            return next((i for i in range(start,end+1) if test(i)),None)
    j=first(3,8,lambda i:c[i]>H)
    g=first(0,8,lambda i:c[i]>=P) if o[0]<P else None
    u=first(g,6,lambda i:c[i]>=P and c[i]>w[i])
    k=first(None if u is None else u+1,7,lambda i:c[i]<=w[i])
    r=first(None if k is None else k+1,8,lambda i:c[i]>w[i])
    ad=zone(c[8]) and c[2]<L
    bz=zone(c[8]) and c[8]>H
    cp=c[8]>max(P,w[8])
    cf=cp and o[0]<P
    cu=cf and u is not None
    flags=dict(Q=True,T=j is not None,RH=c[8]>H,Z=zone(c[8]),AD=ad,
               A=ad and any(map(zone,c[:2])),BZ=bz,B=bz and zone(c[j]),
               CP=cp,CF=cf,CU=cu,C=cu and k is not None and r is not None)
    if cu:
        assert (r is not None)==(k is not None)
    if flags['C']:
        assert 0<=g<=u<=6 and u<k<=7 and k<r<=8
        assert c[r]>=P or r<8
    if bz and j==8:
        assert flags['B']
    cells={'A':((o[0]>U)-(o[0]<L),2*c[8]<=L+U),
           'B':(H<L,2*(c[8]-H)<=H-F),'C':(2*(P-o[0])<=U-L,2*(c[8]-P)<=U-L)}
    return flags,cells,(j,g,u,k,r),w


def timing(p,rows):
    for bits,(flags,cells,(j,g,u,k,r),w) in zip(product([0,1],repeat=3),rows[:8]):
        assert tuple(flags[v] for v in 'ABC')==bits and (j,g,u)==(3,3,3)
        assert (k,r)==((4,5) if bits[-1] else (None,None))
        assert cells==dict(A=(0,False),B=(False,True),C=(True,True))
        assert all(flags[key] for key in flags if key not in ('A','B','C'))
    assert min(t[3][3] for t in rows[:8])==Q(99.03125)
    assert max(t[3][3] for t in rows[:8])==Q(99.6875)
    assert min(t[3][4] for t in rows[:8])==Q(3953,40)
    expected=[('A C','T'),('Z','AD'),('RH','Z BZ B'),('CP','CF'),('B CF','CU'),
              ('C',''),('Q','T Z CP'),('BZ','B'),('C','')]
    for (yes,no),(flags,*_) in zip(expected,rows[8:]):
        assert all(flags[key] for key in yes.split())
        assert not any(flags[key] for key in no.split())
    assert rows[12][2]==(8,8,None,None,None)
    assert rows[13][2][1:]==(6,6,7,8)
    assert rows[-1][2]==(3,3,3,4,8) and rows[-1][3][4]==Q(100.625)
    lowered=p[-1].copy()
    lowered[4]=(100.625,nextafter(113.75,-inf),100.625,100.625)
    assert not marks(lowered)[0]['C']
    early=p[7].copy()
    early[0]=(100,100.5,100,100.5)
    assert marks(early)[2][1:]==(0,0,1,3)
    path=p[7].copy()
    path[3:7]=[(100.5,115.5,100.5,100.5),flat(101),flat(98),flat(100.375)]
    event=marks(path)
    assert event[2]==(3,3,4,5,6) and event[3][3]==Q(100.75) and event[0]['C']
    assert event[3][6]<Q(100.375)<P
    for bit in (0,1):
        gap=make(bit,1,1)
        gap[0]=(98.75,100,98.75 if bit else 97,gap[0][3])
        assert marks(gap)[0]['A']==bit
        cross=[(97,98,97,98)]*3+[flat(99 if not bit else nextafter(99,inf))]+p[7][4:]
        z=marks(cross)[0]
        assert z['BZ'] and z['B']==bit
    return Counter(t[2] for t in rows)


def strata(rows,years):
    return [(17*y+t,h,*rows[(t+h)%17][:2]) for y in range(years)
            for t in range(17) for h in range(17)]


def matched(entries,a,b):
    cells=defaultdict(lambda:[[],[]])
    for date,h,flags,tags in entries:
        if flags[b]:
            cells[h,tags[a]][int(flags[a])].append((date,h))
    groups=[v for v in cells.values() if all(v)]
    mass=sum(min(map(len,v)) for v in groups)
    return mass,[coverage([item for v in groups for item in v[i]]) for i in (0,1)]


def coverage(keys):
    return len({d for d,_ in keys}),len({p for _,p in keys})


def power(rows):
    for a,cols in DEFINITIONS.items():
        for b in cols:
            pairs={(t[0][a],t[0][b]) for t in rows}
            assert {(True,True),(False,True)}<=pairs
            assert ((True,False) in pairs)==(a in 'AC' and b=='T')
    # No T-only case against RH in the planned panel. A separate path keeps the earlier breakout.
    extra=make(1,1,1)
    extra[8]=flat(100)
    z=marks(extra)
    assert z[2][0]==3 and z[0]['T'] and not z[0]['RH']
    assert all(t[0]['T']==t[0]['RH'] for t in rows)
    for a,b in AUX:
        allowed={(t[0][a],t[0][b]) for t in rows}
        assert ((False,True) in allowed)==((a,b)!=('RH','T'))
        allowed.add((z[0][a],z[0][b]))
        assert {(False,True),(True,True)}<=allowed and (True,False) not in allowed
    # Modelled maximum: all slots free, one entry and one timely sale per true flag.
    for years in (4,3):
        data=strata(rows,years)
        def matches(part):
            return [matched(part,a,b) for a,v in D.items() for b in v]
        common=matches(data)
        assert all(coverage==[(17*years,17)]*2 for _,coverage in common)
        assert [v for v,_ in common]==[years*17*k for k in (5,4,6,5,5,4)]
        for a,cols in DEFINITIONS.items():
            for b in cols:
                inside=b!='T' or a=='B'
                for x,y in [(True,inside),(False,True)]:
                    keys=[(d,h) for d,h,f,_ in data if f[a]==x and f[b]==y]
                    assert coverage(keys)==(17*years,17)
                    for omit in range(17):
                        n,p=coverage([(d,h) for d,h in keys if h!=omit])
                        assert n>=16*years and p==16
        for k in range(years):
            folded=matches([v for v in data if v[0]//17!=k])
            assert all(s==[(17*(years-1),17)]*2 for _,s in folded)
        for k in range(17):
            folded=matches([v for v in data if v[1]!=k])
            assert all(s==[(17*years,16)]*2 for _,s in folded)
        print(years,'years, masses',[(a,b,matched(data,a,b)[0]) for a,v in D.items() for b in v])
    for n in (4,5):
        assert n*16+2+4+16==(86 if n==4 else 102)
        assert (2*n+1)*4+2+8+8+8==(62 if n==4 else 70)
    assert 86+2*102==290 and 62+2*70==202 and 24+12*(7+2*17)==516


if __name__=='__main__':
    verify_texts()
    p=patterns()
    rows=list(map(marks,p))
    print(timing(p,rows))
    power(rows)
