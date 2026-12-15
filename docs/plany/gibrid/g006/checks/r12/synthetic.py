from scoring import *
from itertools import permutations,combinations,product
from pathlib import Path
from hashlib import sha256
import subprocess
from exact import pow_equal
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[5]
CARD=HERE.parents[1]/'reserve/R12.md'
SHA='b15fc493f3674d8b624c405556e16004f126cbf5f887112715ddeac836925c7b'

def guard():
    assert __debug__ and PROJECT==Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_gibrid')
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert sha256(CARD.read_bytes()).hexdigest()==SHA
    assert subprocess.check_output(['git','show','42f9f7652:'+str(CARD.relative_to(PROJECT))])==CARD.read_bytes()
    print('R12 42f9f7652',SHA,'PASS')

def tests():
    guard()
    dates=list(pd.date_range("2014-12-01",periods=120))
    rv={t:float(n%2) for n,t in enumerate(dates)}
    h=history({'A':rv,'IRAO':rv})
    assert h['A',dates[0]][0][5]==1e-4 and h['A',dates[1]][1][5]==2
    for j in L:
        assert h['A',dates[j]][1][j]==0 and h['A',dates[j-1]][1][j]!=0
        assert h['IRAO',dates[dates.index(BAD)+1]][1][j]==1
    assert h['IRAO',BAD]==h['A',BAD]
    for date in (dates[23],dates[90]):
        short=[e for e in rv.items() if e[0]<date]
        assert experts(short,'A')==h['A',date]
        assert history({'A':{d:x if d<date else 33. for d,x in rv.items()}})['A',date]==h['A',date]
    cut=dates[60]
    source={'A':rv,'B':dict(list(rv.items())[::2]),'IRAO':rv}
    mature=list(pairs(source,cut))
    assert all(v<cut and not(i=='IRAO' and v==BAD) for i,t,v,y in mature)
    short={i:{d:y for d,y in vals.items() if d<cut} for i,vals in source.items()}
    mutated={i:{d:y if d<cut else 23 for d,y in vals.items()} for i,vals in source.items()}
    assert mature==list(pairs(short,cut))==list(pairs(mutated,cut))
    assert list(pairs({'A':rv},dates[22],True))==[]
    assert list(pairs({'A':rv},dates[23],True))[0][2]==dates[22]
    print('PASS personal clocks, fallback, missing, IRAO, physical truncation, tp=cut and future')
    data=[(1,2,1,1),(1,2,2,4),(1,2,3,7)]
    a=estimate(data)
    assert a[0][1]<0 and a[0][2]==0 and a[1][1]==0
    assert estimate([(0,2,1,3)])[0][1]==0
    mean=lambda seq:join(seq).scale(F(1,len(seq)))
    for j in range(3):
        U,K,J=a[j]
        r=[F(z[0],z[2]) for z in data]
        b=[F(z[2],z[j+1])-1 for z in data]
        g=[atom(0,F(z[j+1],z[2])) for z in data]
        costs=[mean([g[s]+atom(y*b[s]) for s,y in enumerate(perm)]) for perm in permutations(r)]
        assert (mean(costs)-U).sign()==0 and (costs[0]-U-atom(K)).sign()==0
        terms=[atom(F(z[0])*(F(1,z[j+1])-F(1,z[2])),F(z[j+1],z[2])) for z in data]
        assert (mean(terms)-U-atom(K)).sign()==0
    assert (atom(0,4)-atom(0,2).scale(2)).sign()==0
    assert (atom(0,4)-atom(0,2).scale(2)+atom(F(1,10**70))).sign()==1
    assert (atom(0,F(100000000000000000001,10**20))-atom(F(1,10**20))).sign()==-1
    assert best([atom(0,2),atom(0,4).scale(F(1,2)),atom(2)])==5
    print('PASS exact zeros, strict signs, permutations, denominator and both decompositions')
    for Q in ([],[1]):
        sel,_=frozen(NAMES,Q,{})
        assert all(x['A']==x['U']==x['C']==x['B01']==22 for x in sel.values())
    def fake(d):
        return [(atom(1),F(d),0),(atom(0),F(0),0),(atom(4),F(0),0)]
    stats={(t,q):fake(-3 if i<9 or q==1 else 0) for i,t in enumerate(NAMES) for q in (1,2)}
    sel,_=frozen(NAMES,[1,2],stats)
    assert status(sel)==(17,9,F(9,17),'split')
    assert all([a['U']==22 and a['A']==5 for a in sel.values()])
    assert [a['C'] for a in sel.values()]==[5]*9+[22]*8
    for v in (0,1):
        ss={i:dict(A=5,U=22,C=5 if v else 22) for i in NAMES}
        assert status(ss)[-1]==('all_kept' if v else 'none_kept')
    assert status({0:dict(A=5,U=5,C=5)})[-1]=='no_candidates'
    for i in range(3):
        for j in range(3):
            assert {(i+k)%3 for k in (1,2)}==set(range(3))-{i}
    small=[1,3,6,9];k=2
    for perm in permutations(small):
        expected=sum(sum(perm[i] for i in ids) for ids in combinations(range(4),k))/6
        assert expected==sum(small)*k/4
    x=[F(1),F(3)]
    def within(a):return join(y[2] for y in decompose([(F(1,2),i) for i in a]))
    assert (within(x)+within(x[::-1])-within([x[0]]*2)-within([x[1]]*2)).sign()>0
    d=dates[-1]
    obs={d:[(i,d,2 if j<9 else 1,{5:2,22:1,63:3},F(1,17)) for j,i in enumerate(NAMES)]}
    ledger,_,m=assess(obs,sel,F(9,17),True)
    assert len(m['C/R']['wins'])==17 and all(m[x]['positive'] for x in ['C/R','C/A','C/U'])
    core={r['rule']:r for r in ledger if not r['ticker']}
    assert abs(core['C/R']['m17']-(9*core['C/A']['m17']+8*core['C/U']['m17'])/17)<1e-14
    print('PASS split/cold/full/empty, all permutations, subsets, nonlinear within, C 17 wins')
if __name__=='__main__':tests()
