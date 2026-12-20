"""Accounting and upper envelopes for 24 daytime books, across both clocks."""
from collections import defaultdict
from decimal import Decimal as D
from fractions import Fraction as Q

from audit06.aggregate import group,count
from audit07.calendar_check import DAYS
from audit07.groups import PARTS,MONEY,UNIT
SLOT=D(float(UNIT))
YEARS={'R':7,'R1':4,'R2':3}
KINDS=('entry','financial')
DIAG='AJ-Q BY-Q AR-A2 BR-B2 CR-C2 A-B A-C B-C'.split()
NESTED={('A','AJ'),('B','BY'),('C','Q')}
CHOICES='actual hold price gross net x upper_gross upper_net upper_x'.split()


def comparisons():
    pairs={(k,z) for k,others in MONEY.items() for z in others}
    both=pairs|{tuple(v.split('-')) for v in DIAG}
    modes=both|{('E_'+k,'E_'+z) for k,z in both}|{('E_'+k,'E_REF') for k in MONEY}
    assert len(modes)==41
    return modes


def levels(x,same):
    same(x['gross'],x['gap']+x['body']+x['payout'])
    same(x['fee'],x['turn']*D('0.0005'))
    same(x['net'],x['gross']-x['fee'])
    same(x['x'],x['net']-x['rf'])
    same(x['turn']/17,x['sides']*SLOT/17)
    same(x['nominal']/17,x['n']*SLOT/17)
    assert 0<=x['strict']<=x['n'] and x['load']>=0


def reconcile(z,pieces,same):
    a,b=z['a'],z['b']
    nested=(a.removeprefix('E_'),b.removeprefix('E_')) in NESTED
    for side,k,tag in [(0,b,'right_'),(1,a,'left_')]:
        rows=[r for r in pieces if r['side']==side]
        assert all(r['book']==k and r['side']==side and r['accepted']<=r['rights']<=r['keys'] for r in rows)
        fields=('n sides bars nominal turn strict strict_net load gross gap body payout fee net rf x residual').split()
        whole={f:z[tag+f] for f in fields}
        levels(whole,same)
        same(whole['strict_net']-z[tag+'strict_rf'],z[tag+'strict_x'])
        for f in fields:
            same(count(rows,f)/D(17),whole[f]/D(17))
        for r in rows:
            levels(r,same)
            if nested:
                assert r['state'] not in ('ADDED','CHANGED')
            for f in ('net','rf','x','fee','gross'):
                u=r['unit_'+f]
                if r['n']:
                    same(u*r['n']*SLOT/D(17),r[f]/D(17))
                else:
                    assert u is None
            if whole['turn']:
                same(r['share']*whole['turn']/D(17),r['turn']/D(17))
            else:
                assert r['share'] is None
    diff=z['left_net']-z['right_net']
    same(z['delta'],diff)
    same(z['saved'],z['right_fee']-z['left_fee'])
    same(z['gross'],z['left_gross']-z['right_gross'])
    same(z['delta'],z['gross']+z['saved'])
    same(z['new']-z['lost']+z['common'],z['delta'])
    for state,side,key in [('ADDED',1,'new'),('LOST',0,'lost')]:
        same(count([x for x in pieces if x['state']==state and x['side']==side],'net'),z[key])
    if nested:
        same(-z['lost'],z['delta'])
    if z['delta']:
        assert float(z['ratio'])==float(Q(z['ratio_exact']))
        same(z['ratio']*z['delta'],z['saved'])
    else:
        assert z['ratio_exact'] is z['ratio'] is None
    left,right=z['left_n'],z['right_n']
    if left and right:
        u,v=z['left_net']/D(left),z['right_net']/D(right)
        same(z['frequency'],(left-right)*(u+v)/2)
        same(z['quality'],(left+right)*(u-v)/2)
    else:
        assert z['frequency'] is z['quality'] is None
    l,r=z['left_load'],z['right_load']
    for k in ('net','x'):
        if l and r:
            same(z['same_'+k],min(l,r)*(z['left_'+k]/D(l)-z['right_'+k]/D(r)))
        else:
            assert z['same_'+k] is None


def book_pairs(t,same):
    grid=group(t['exchange'],'a b part axis')
    assert set(grid)=={(a,b,p,k) for a,b in comparisons() for p in YEARS for k in KINDS}
    costs=defaultdict(list)
    for x in t['margins']:
        costs[x['a'],x['b'],x['part'],x['axis']].append(x)
    assert set(costs)<=set(grid)
    diff=group(t['differences'],'a b part')
    for key,z in grid.items():
        a,b,p,k=key
        reconcile(z,costs[key],same)
        row=diff[a,b,p]
        same(z['delta']/D(17),row['entry_net' if k=='entry' else 'net'])
        if k=='financial':
            same(z['gross']/D(17),row['gross'])
            same(z['saved']/D(17),-row['fee'])
            same((z['left_x']-z['right_x'])/D(17),row['xs'])
        if p=='R':
            for field in ('left_net','right_net','left_rf','right_rf','gross','saved','delta'):
                same(z[field],sum(grid[a,b,part,k][field] for part in PARTS))
                same(z[field],grid[a,b,p,'entry'][field])


def bound(row,same):
    same(row['target'],D('.018')*YEARS[row['part']]*17)
    same(row['gross']-row['fee'],row['net'])
    same(row['net']-row['rf'],row['x'])
    night=row['night_gross']-row['night_fee']
    for col,key,extra in [('actual_gap','net',night),('pre_gap','upper_gross',row['night_gross']),
                          ('net_gap','upper_net',night),('day_only_pre_gap','upper_gross',0),
                          ('day_only_net_gap','upper_net',0)]:
        same(row[col],row[key]+extra-row['target'])
    n=row['buys']
    assert 0<=n<=row['rights'] and row['campaigns']==n+row['carry'] and row['carry']>=0
    assert row['upper_net']+D('2e-12')>=row['net'] and row['upper_gross']+D('2e-12')>=row['gross']
    for k,f,t in [('need_gross',0,row['night_gross']),('need_paid',row['fee'],night)]:
        if n:
            same(row[k]*n*SLOT/D(10000),row['target']+f-t)
        else:
            assert row[k] is None
    if n and row['net']>0:
        same(row['required']*row['net']/n,max(0,row['target']-night))
        same(row['frequency']*row['rights']*row['net']/n,max(0,row['target']-night))
    else:
        assert row['required'] is row['frequency'] is None


def upper(t,same):
    grid=group(t['targets'],'book part axis')
    assert set(grid)=={(p+k,r,m) for p in ('','E_') for k in DAYS for r in YEARS for m in KINDS}
    prices=group(t['maxima'],'book part outcome criterion')
    groups=defaultdict(list)
    for (a,p,state,k),q in prices.items():
        assert (a,p,'entry') in grid and state in ('CLOSED','OPEN','ROLLED') and k in CHOICES
        groups[a,p,state].append(k)
        assert q['n']+q['missing']==q['buys'] and q['held']<=q['n']
        for field in ('gross','net','x'):
            assert q['n']==sum(q[field+'_'+sign] for sign in ('positive','negative','zero'))
        if q['n']:
            same(q['gross_sum']-q['fee_sum'],q['net_sum'])
            same(q['net_sum']-q['rf_sum'],q['x_sum'])
        if k in ('actual','upper_gross','upper_net','upper_x'):
            assert not q['missing']
    assert all(set(v)==set(CHOICES) for v in groups.values())
    clock=group(t['clock'],'book part')
    for (a,p,k),r in grid.items():
        bound(r,same)
        chosen=PARTS if p=='R' else (p,)
        same((r['net']+r['night_gross']-r['night_fee'])/D(17),
             sum(clock[a,d]['net' if k=='financial' else 'entry_net'] for d in chosen))
        f=[x for x in t['funnel'] if x['book']==a and x['part'] in chosen]
        assert r['rights']==count(f,'rights') and r['buys']==count(f,'bought')
        if k=='entry':
            for criterion,col,key in [('actual','net','net'),('upper_gross','gross','upper_gross'),
                                      ('upper_net','net','upper_net')]:
                rows=[x for (u,v,_,c),x in prices.items() if u==a and v in chosen and c==criterion]
                assert count(rows)==r['buys']
                same(count(rows,col+'_sum'),r[key])


def sleeves(t,same):
    extra=[q for q in t['composition'] if q['section']=='sleeve']
    grid=group(extra,'book kind ticker')
    assert len(grid)==12*2*17
    for r in grid.values():
        for k in ('rights','submitted','buys','sales','net','turn'):
            same(r[k],r['solo_'+k])
    risk=group([q for q in t['risk'] if q['section']=='sleeve'],'book part scope')
    assert len(risk)==12*3*5
    for (a,p,scope),r in risk.items():
        same(r['joint'],r['day']+r['night'])
        if scope=='joint_loss':
            assert r['n']==r['joint_days']
        if scope=='entire':
            for key,book in [('joint','E_'+a),('day',a),('night','E_REF')]:
                same(r[key],sum(q['net'] for q in t['clock'] if q['book']==book and p in ('R',q['part'])))
