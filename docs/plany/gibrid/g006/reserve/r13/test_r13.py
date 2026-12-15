"""Pure synthetic R13 §22 checks."""
from datetime import date,timedelta
from fractions import Fraction as Q
import hashlib
import itertools
import math
import pytest
import experiment as cli
import metrics
from selection import (BRK,NAMES,MEM,POLICIES,apply,profiles,training,experts,trend,
                       sign,states,peers,pick,levels,mask,hash_key,fit,core,estimate,ALL)


def history(n=260,start=date(2014,7,1),offset=0):
    return [(start+timedelta(days=k),k,float((k+offset)%9+1)) for k in range(n)]


def test_window_fallback_zero_and_break():
    h=history(150,BRK-timedelta(days=70))
    h[70]=BRK,70,10000.
    e=experts(h,'IRAO')
    for j in MEM:
        assert e[h[j-1][0]][1][j]=='expanding'
        assert e[h[j][0]][1][j]=='window'
        assert e[h[j+70][0]][1][j]=='expanding'
        assert e[h[j+70][0]][0][j]<10
        assert e[h[j+71][0]][1][j]=='window'
    assert all(v[0][5]==1e-4 for v in experts([(d,i,0.) for d,i,y in h],'A').values())
    st=states({'IRAO':h})
    assert all('IRAO' not in st.get(h[k][0],{}) for k in range(70,75))
    assert 'IRAO' in st[h[75][0]]


def test_ties_and_thresholds():
    assert pick(levels(2.,2.,2.),Q(20))==5
    assert pick(levels(2.,1.,1.),Q(1))==22
    assert pick(levels(2.,1.,3.),Q(0))==22
    assert pick(levels(2.,1.,3.),Q(3))==63
    assert pick(levels(1.,math.nextafter(1.,2.),3.),Q(1))==5
    assert pick(levels(1.,math.nextafter(1.,2.),3.),Q(math.nextafter(1.,2.)))==22


def test_order_permutation_preserves_prices():
    h=history(65)
    a=h[-6:-1]
    others=[h[:-6][i] for i in range(len(h)-6)]
    perm=[(t,k,a[l][2]) for (t,k,_),l in zip(a,(3,0,2,4,1))]
    old=experts(h,'A')[h[-1][0]]
    assert old==experts(others+perm+h[-1:],'A')[h[-1][0]]
    assert trend([row[2] for row in a])[1]==trend([row[2] for row in perm])[0]
    assert trend([1,1,1,1,1])==(0,0)
    assert trend([1,2,3,4,5])==(1,0)


def test_same_roster_and_peer_threshold():
    d=date(2015,1,3)
    p=date(2014,12,31)
    names=NAMES[:14]
    s={d:{n:(1,0) for n in names},p:{n:(-1,0) for n in names}}
    s[p].pop(names[-1])
    s[d][names[0]]=(-1,1)
    m,mp,roster=peers(d,p,names[0],s)
    assert (m,mp)==(1,-1) and len(roster)==12
    assert names[0] not in roster and names[-1] not in roster
    s[d].pop(names[1])
    assert peers(d,p,names[0],s)[:2]==(None,None)


def test_physical_prefix_and_current_date_removed():
    cut=date(2015,1,1)
    data={name:history(offset=i) for i,name in enumerate(NAMES)}
    full=profiles(data)
    muted={name:[(t,k,y if t<cut else y*9+5) for t,k,y in h] for name,h in data.items()}
    truncated={name:[v for v in h if v[0]<cut] for name,h in data.items()}
    original={}
    for name in NAMES:
        original[name]=cli.block(name,full[name],data[name],cut,cut)
    for altered in [muted,truncated]:
        f=profiles(altered)
        for name in NAMES:
            assert [r for r in f[name] if r['date']<cut]==[r for r in full[name] if r['date']<cut]
            assert cli.block(name,f[name],altered[name],cut,cut)==original[name]
    # The query key stays exogenous. No current or future price supplied to donors.
    a=NAMES[0]
    truncated[a].append((cut,len(truncated[a]),0.))
    query=profiles(truncated)[a][-1]
    assert query==next(r for r in full[a] if r['date']==cut)
    assert query['d']==date(2014,12,31) and query['old']==date(2014,9,30)
    assert next(r for r in full[a] if r['date']==cut+timedelta(days=1))['old']==date(2014,12,31)
    mature=training(full[a],data[a],cut)
    assert all(v<cut for row,v,y in mature)
    assert len(training(full[a],data[a],cut+timedelta(days=1)))==len(mature)+1


def synthetic_row():
    return dict(X=1,Xp=0,M=-1,Mp=0,ok=True,date=date(2015,2,1),ticker='A',
                E5=.5,E22=1.,E63=2.)


def test_cold_and_one_quarter():
    r=synthetic_row()
    for n in (0,1,21,22,23):
        s=[(r,date(2014,10,1)+timedelta(days=i),Q(1)) for i in range(n)]
        groups,p,elig,cal,n0,k=fit(s)
        assert not elig and n0==k==0
        out=apply(r,p['all'],elig,n>=22,n0,k)
        assert all(out[l]==22 for l in POLICIES[3:])
        assert out['E5']==5 and out['E63']==63
    r['ok']=False
    assert not apply(r,{}, {},True,0,0)['supported']


def test_constant_market_no_second_shrink():
    group={k:(0,Q(0)) for k in ALL}
    group['U',]=60,Q(90)
    group['A',1]=30,Q(60)
    group['B',1,1]=30,Q(60)
    group['TB',1,1]=10,Q(20)
    p=estimate(group)
    assert p['A',1]==p['B',1,1]==p['B',1,-1]==p['TB',1,1]
    assert p['B',0,1]==p['A',0]==p['U',]


def test_cohort_stability_and_hash_gate():
    r=synthetic_row()
    p={k:Q(1) for k in ALL}
    p['B',1,-1]=Q(2)
    assert core(r,p,{(1,-1):(Q(2),Q(3))},True)[-1]
    assert not core(r,p,{(1,-1):(Q(1),Q(3))},True)[-1]
    assert not core(r,p,{},True)[-2]
    H=hash_key('A',date(2015,2,1))
    assert H==int(hashlib.sha256(b'R13|A|2015-02-01').hexdigest(),16)
    assert not mask(0,0,H) and not mask(4,0,H) and mask(4,4,H)
    assert not mask(2,1,2**255) and mask(2,1,2**255-1)
    for n,k in [(0,0),(1,0),(1,1),(3,2)]:
        a=apply(r,p,{(1,-1):(Q(2),Q(3))},True,n,k)
        assert a['C']==(63 if n else 22) and a['TC']==(63 if mask(n,k,H) else 22)
    a=apply(r,p,{(1,-1):(Q(2),Q(3))},True,1,1)
    r['E63']=1.
    b=apply(r,p,{(1,-1):(Q(2),Q(3))},True,1,1)
    assert a['C']!=a['A'] and b['C']==b['A']


def test_actual_deletion_effects():
    r=synthetic_row()
    sample=[]
    for q in (4,7,10):
        for j in range(24):
            info={**r,'M':-1 if j<12 else 1}
            y=Q(3 if j<12 else 1)
            sample.append((info,date(2014,q,1)+timedelta(days=j),y))
    groups,p,e,cal,n,k=fit(sample)
    assert len(groups)==4 and (1,-1) in e
    for omit in (4,7,10):
        small=[row for row in sample if row[1].month!=omit]
        g,pi,*_=fit(small)
        assert p['2014Q'+str(omit//3+1)]==pi['all']
    assert all(r['supported'] for r in cal)
    # A rare cell limited to one quarter cannot survive its own deletion.
    restricted=[({**row,'M':1 if v.month>4 else row['M']},v,y) for row,v,y in sample]
    assert (1,-1) not in fit(restricted)[2]


def test_price_relation_and_permutation():
    v=[(date(2015,1,k+1),Q(k+1),Q(a)) for k,a in enumerate((1,0,1,-1))]
    j,d=metrics.decompose(v,Q(1))
    actual=sum(y*a for _,y,a in v)
    others=[sum(y*a for (_,_,a),y in zip(v,s))
            for s in itertools.permutations([y for _,y,_ in v])]
    assert actual-j==sum(others)/len(others)
    assert actual-d==sum(a for _,_,a in v)
    r=synthetic_row()
    levels={p:1. for p in POLICIES}
    levels.update(U=2.,nondegenerate=False)
    rows=[('A',r['date'],date(2015,3,1),1.,levels)]
    out=metrics.audit(rows,['A'],{'A':Q(1)},[])[0]['A/U']
    assert out['m17']>0 and out['J']==0 and out['P']==out['m17']


def test_synthetic_full_flow_and_mixed_support():
    names=NAMES
    data={n:history(279,offset=i) for i,n in enumerate(names)}
    start,stop=date(2015,1,1),date(2015,4,1)
    f=profiles(data)
    valid,means={},{}
    query=[]
    for n in names:
        results,means[n],valid[n]=cli.block(n,f[n],data[n],start,stop)
        query.extend(cli.tag(dict(ticker=n),results['forecasts']))
        assert all(r['active'] for r in results['codes'])
    answers,z=cli.labels(data,query,stop,False,valid)
    scores=metrics.audit(z,names,means,[])
    tags=dict(branch='E2016',block='2015Q1',h=22)
    tests=cli.decision.evaluate(tags,names,scores,valid)
    ledger=cli.ledger(tags,answers,scores,tests)
    assert len(ledger)==17 and sum(r['attempts'] for r in ledger)==10
    assert all(row['status']=='ok' for row in ledger)
    assert len(cli.ledger(dict(**{**tags,'block':'2016'}),answers,scores,tests))==136


def test_rejection_can_help_or_harm():
    p={key:Q(1) for key in ALL}
    p['B',1,-1]=Q(2)
    r=synthetic_row()
    switch=apply(r,p,{(1,-1):(Q(1),Q(3))},True,2,1)
    assert switch['candidate'] and not switch['stable']
    assert switch['C']==switch['A']!=switch['B']
    f,g=r['E'+str(switch['C'])],r['E'+str(switch['B'])]
    assert 1/g-1/f+math.log(g/f)>0
    assert 2/g-2/f+math.log(g/f)<0


def test_empty_source_of_labels():
    r=synthetic_row()
    gate={'A':False}
    meta=dict(branch='E2016',block='2015Q1',h=22)
    scores=metrics.audit([],['A'],{'A':None},[])
    statuses=cli.decision.evaluate(meta,['A'],scores,gate)
    assert all(v['status']=='unavailable' for v in statuses)
    assert all(row['status']=='missing' for row in cli.ledger(meta,[],scores,statuses))
