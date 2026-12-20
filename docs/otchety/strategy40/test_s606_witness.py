"""Arithmetic of S6-06's fictional examples only. No prices, strategy or position engines."""
from fractions import Fraction as F

import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
PINS=[
    "e7ba23842b15d37a4999f556dd8ade5fbf2ea20925db8787496f72b92bd28649",
    "e91d0e02097c39e13d36798d3b33127090facc9b633d864fc5eadbef5cea9baf",
    "2cc5be632895f2bb7a9bb9877dea967a53c6154a3ea80a167a47b0a6dfac98eb"
]


def test_three_texts():
    for name,pin in zip(('CARD06','CONTRAST06','POWER06'),PINS):
        assert hashlib.sha256((HERE/'S6'/(name+'.md')).read_bytes()).hexdigest()==pin


def demo(no):
    def flat(v): return (v,)*4
    assert 1<=no<=20
    a,b,c=map(int,f'{min(7,no-1):03b}')
    x=98.5+a
    y=101.25-b*.625
    z=100.625-c*2.625
    p=[(100,100,2*x-100,x),(x,100,2*x-100,x),(98.5,100,97,98.5),flat(y),flat(z)]+[flat(100.625)]*3+[flat(100.75)]
    if no==9:p[0]=(100,102,97,x)
    if no==10:p[2]=flat(99.5)
    if no==11:p[-1]=flat(101.25)
    if no==12:p[0]=(100.5,100.5,98.5,x)
    if no==13:p[3:8]=[flat(100)]*5
    if no==14:p[3:6]=[flat(100)]*3;p[7]=flat(98)
    if no==15:p[3:]=[flat(98)]*6
    if no==16:p[3]=flat(101)
    if no==17:p[4]=(100.625,113.75,100.625,100.625)
    if no==18:p[-1]=flat(100)
    if no in (19,20):p=[(100,112 if no==19 else 100,98,99)]+list(map(flat,[100.5,102,94,100,100,100,100,100.75]))
    assert all(l<=min(o,v)<=max(o,v)<=h for o,h,l,v in p)
    W=[sum(F(x) for bar in p[:i+1]for x in bar[1:])/(3+3*i) for i in range(9)]
    H=max(t[1] for t in p[:3]);low=min(t[2] for t in p[:3]);C=[v[-1] for v in p];O=p[0][0];P=100.5
    inside=lambda c:99<c<101
    first=lambda m:next(m,10)
    j=first(i for i in range(3,9)if C[i]>H)
    g=first(i for i in range(9) if O<P<=C[i])
    u=first(i for i in range(g,7)if C[i]>=P and C[i]>W[i])
    k=first(i for i in range(u+1,8)if C[i]<=W[i])
    r=first(i for i in range(k+1,9)if C[i]>W[i])
    e=C[8];rh=e>H;z=inside(e);ad=z and C[2]<99;bz=rh and z;cp=e>max(P,W[-1]);cf=cp and O<P;cu=cf and u<=6
    tags=dict(Q=True,T=j<=8,RH=rh,Z=z,AD=ad,A=ad and any(map(inside,C[:2])),BZ=bz,B=bz and inside(C[j]),CP=cp,CF=cf,CU=cu,C=cu and r<=8)
    cells={'A':((O<99)-(O>101),e<=100),'B':(H<99,2*(e-H)<=H-low),'C':(2*(P-O)<=2,2*(e-P)<=2)}
    return tags,cells,(j,g,u,k,r),W


def test_truth_table_and_extreme_examples():
    for i in range(1,9):
        tags,cells,path,w=demo(i)
        assert [int(tags[k]) for k in 'ABC']==list(map(int,f'{i-1:03b}'))
        assert path[:3]==(3,3,3) and cells==demo(1)[1]
        assert all(tags[k] for k in 'Q T RH Z AD BZ CP CF CU'.split())
    assert demo(9)[0]['C'] and demo(9)[0]['A'] and not demo(9)[0]['T']
    assert demo(13)[2]==(8,8,10,10,10)
    assert demo(14)[2]==(6,6,6,7,8)
    assert demo(17)[2]==(3,3,3,4,8)
    assert demo(17)[3][4:8]==[F(805,8)]*4
    assert demo(18)[0]['T'] and not demo(18)[0]['RH']
    assert demo(19)[2]==(10,1,2,3,4) and demo(20)[2]==(10,1,1,3,4)
    assert demo(19)[3][:5]==[103,F(407,4),F(611,6),F(799,8),F(999,10)]
    assert demo(19)[0]['C'] and demo(20)[0]['C']


def test_rights():
    cases=[demo(i)[0] for i in range(1,18)]
    for s,controls in {'A':['Q','Z','AD'],'B':['Q','T','RH','Z','BZ'],'C':['Q','CP','CF','CU']}.items():
        for v in controls:
            assert {(x[s],x[v]) for x in cases}.issuperset({(1,1),(0,1)})
            assert all(not x[s] or x[v] for x in cases)
    for s in 'AC':
        assert {(x[s],x['T']) for x in cases}=={(0,0),(0,1),(1,0),(1,1)}
    assert all(x['RH']==x['T'] for x in cases)


def test_matching_support_for_one_mode():
    from collections import Counter
    cases=[demo(i) for i in range(1,18)]
    expected=[5,4,6,5,5,4]
    for k,b,want in zip('AABBCC','Z AD RH BZ CF CU'.split(),expected):
        counts=[Counter(cells[k] for tags,cells,*_ in cases if tags[b] and tags[k]==value)
                for value in (True,False)]
        assert sum((counts[0]&counts[1]).values())==want
        for years in (4,3):
            block=17*years
            match=counts[0]&counts[1]
            for side in (True,False):
                keys={(day,stock) for day in range(block) for stock in range(17)
                      for (tag,cell,*_) in [cases[(day+stock)%17]]
                      if tag[b] and tag[k]==side and match[cell[k]]}
                assert len({i for i,j in keys})==block
                for cut in range(17):
                    assert len({i for i,j in keys if j!=cut})>=16*years
                assert len({j for i,j in keys})==17
