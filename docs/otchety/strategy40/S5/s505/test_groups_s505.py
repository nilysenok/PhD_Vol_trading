from datetime import date
from dataclasses import replace
from fractions import Fraction as Q
import pandas as pd
import pytest
from candidate.liquidity import rows as shadow
from candidate.path import Opening
from conditional.schedule05 import address
from capital05_money import WEIGHT
from r05_adapter import PAPERS
from s505 import reserve,author,peer
from s505.artificial import grid,window
from s505.rights import execute
from s505.schema import DAY
from s505.coverage import Case,FOUR,LABELS,MANDATORY,matched,memberships,folds


def test_three_reservations():
    d=date(2017,5,16)
    own={p:{address(d,k):Opening(False) for k in range(1,55)} for p in PAPERS}
    market={'bary':{p:pd.DataFrame({'vremya':list(own[p])}) for p in PAPERS}}
    nights={p:[d] if p=='AFLT' else [] for p in PAPERS}
    bars=list(window(d,'AFLT',5,10))
    known={(d,'AFLT'):author.scan(bars,d)['AFLT']}
    for role in ('author','independent'):
        _,orders=execute(market,role,'E_C',known,nights,own)
        assert orders.kind.tolist()==['FIRST','AGAIN','NIGHT']
        trades=pd.DataFrame({'ticker':orders.ticker,'vhod':orders.entry,'vyhod':orders.exit,
                             'cena_vhoda':100.,'cena_vyhoda':100.})
        result=reserve.attach(orders,trades)
        assert reserve.check(result,trades)==2
        assert list(result.full_need)==[0,2/2001,4/2001]
        assert list(shadow(trades).deficit)==[0,2/2001,2/2001]
        result.loc[2,'full_need']=2/2001
        with pytest.raises(ValueError):
            reserve.check(result,trades)


def example():
    return [Case(date(2017+i%2,5,16),'AFLT',5,'X',1,3,i,x,x,Q(x))
            for i,x in enumerate((0.,4.,5.,6.))]


def test_interaction():
    rows=[replace(q,day=date(2017,5,15+i)) for i,q in enumerate(example())]
    scores=matched('C_XX',rows)
    assert scores['weight']==1 and [q['signs'][0] for q in scores['deltas']]==[1,1,1,-1]
    assert [Q(*map(int,q['ratios'][0]))*Q(WEIGHT) for q in scores['deltas']]==[2,1,6,-3]
    assert matched('C_XX',list(reversed(rows)))==scores
    assert matched('C_XX',rows[:-1])['deltas'] is None
    changed=[*rows[:-1],replace(rows[-1],day=date(2018,5,16))]
    assert matched('C_XX',dict(folds(changed,1))['2018'])['weight']==0
    assert matched('C_XX',[replace(q,money=0.) for q in rows])['deltas'][-1]['signs']==[0,-1,-1]


@pytest.mark.parametrize('which',LABELS)
def test_empty(which):
    assert matched(which,[])==dict(raw=[dict(n=0,dates=0,tickers=0)]*(4 if which in FOUR else 2),
        matched=[dict(n=0,dates=0,tickers=0)]*(4 if which in FOUR else 2),weight=0,cells=0,common=0,
        status='INSUFFICIENT',values=None,deltas=None)


def test_wrong_parts():
    x,y,*_=example()
    with pytest.raises(ValueError):
        matched('C_XX',[x,replace(y,day=date(2019,5,16))])
    with pytest.raises(ValueError):
        matched('C_XX',[x,x])
    with pytest.raises(ValueError):
        matched('C_YY',[x])


def test_assignments():
    assert len(MANDATORY)==10
    sets={(k,a):[] for k in LABELS for a in (1,2)}
    markers={}
    for d,p,t,mode,bars in grid():
        a=author.scan(bars,d)[p]
        b=peer.scan(bars,d)[p]
        assert a==b
        if mode>=14:
            assert not a.f.t
            continue
        assert a.f.t==t
        part=1 if d.year<2019 else 2
        state='X' if mode<7 else 'Y'
        markers.setdefault((part,t,mode),[]).append((d,p))
        for label,base,band,group in memberships(a.f,state):
            assert base in DAY and a.rule(base,state)
            sets[label,part].append(Case(d,p,t,state,1,band,group,0.,0.,Q()))
    assert len(markers)==2*2*14
    for (part,t,mode),keys in markers.items():
        assert len({d for d,p in keys})==34
        assert all(len({d.year for d,k in keys if k==p})==2 for p in PAPERS)
        assert min(len({d for d,_ in keys if d.year!=y}) for y in {d.year for d,_ in keys})==(
            25 if part==1 else 22)
        assert min(len({d for d,s in keys if s!=p}) for p in PAPERS)==32
    for (label,part),rows in sets.items():
        result=matched(label,rows)
        assert result['status']=='SUPPORTED' and result['weight']>0
        assert all(q['signs']==[0,0,0] for q in result['deltas'])
        assert all(q['dates']>=68 and q['tickers']==17 for q in result['matched'])
        assert len(list(folds(rows,part)))==22-part
        for subset in ([r for r in rows if r.p in PAPERS[:4]],
                       [r for r in rows if r.day in set(sorted(set(z.day for z in rows))[:19])]):
            assert matched(label,subset)['status']=='INSUFFICIENT'
