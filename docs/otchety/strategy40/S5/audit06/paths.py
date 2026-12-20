"""Accounting and exposure checks on the signed aggregates only, with no row-level inputs."""
from decimal import Decimal as D
from fractions import Fraction
from copy import deepcopy

from audit06 import aggregate as a

COST=D('0.0005')
UNIT=D.from_float(float(Fraction(2000,2001)))
TRIM=('N','search','binary')
MONEY=dict(A=['Q','TA','AH','GA'],B=['Q','TB','BY','GB'],C=['Q','TC','GC'])
WIDE=[('TA','Q'),('AH','TA'),('TB','Q'),('BY','TB'),('TC','Q'),('A','B'),('A','C'),('B','C')]
PRIMARY=[(p+i,p+k) for p in ('','E_') for i,cols in MONEY.items() for k in cols]+[
    ('E_'+i,'E_REF') for i in MONEY]
AUX=[(p+i,p+k) for p in ('','E_') for i,k in WIDE]
assert len(set(PRIMARY+AUX))==41
FILLED={'CLOSED','LATE_EXIT','CENSORED','FORCED_OVERNIGHT'}


def audit_masks(t,n):
    """Check all six exact denominators before making the legacy view."""
    assert n is None or (type(n) is int and n==20978)
    rows=a.group(t['adjustment'],'book masks')
    base=a.group(t['maxT'],'book masks')
    assert set(rows)==set(base)=={(k,q) for k in MONEY for q in (16,128)}
    for (book,count),q in rows.items():
        ref=base[book,count]
        assert type(count) is int and type(q['n']) is int and type(q['nmax']) is int
        assert all(q[k]==ref[k] for k in ('n','nmax','observed','holm'))
        assert 1<=q['n']<=q['nmax']<=count
        assert q['raw']==D(q['n'])/count and q['maxT']==D(q['nmax'])/count
        if n is None:
            assert all(q[k] is None for k in TRIM)
            assert ref['attempts'] is None and ref['guard'] is None
        else:
            assert type(q['N']) is int and q['N']==ref['attempts']==n
            assert q['search']==ref['guard']==min(D(1),D(n*q['n'])/count)
            b=q['binary']
            assert type(b) is int and 1<=b<=64 and 2**(b-1)<20*n<=2**b


def legacy_view(t,n):
    audit_masks(t,n)
    rows=deepcopy(t['adjustment'])
    for row in rows:
        for k in TRIM:
            row[k]=None
    return dict(t,adjustment=rows)


def prove_view(t,copy):
    assert set(t)==set(copy) and all(t[k] is copy[k] for k in t if k!='adjustment')
    assert t['adjustment'] is not copy['adjustment'] and len(copy['adjustment'])==len(t['adjustment'])==6
    for q,r in zip(t['adjustment'],copy['adjustment']):
        assert q is not r and set(q)==set(r)
        assert all(r[k] is None if k in TRIM else r[k]==q[k] and type(r[k]) is type(q[k]) for k in r)


def total(rows,k):
    return sum((D(x[k]) for x in rows if x[k] is not None),D(0))


def gap_paths(t,check):
    """Components, time, cost and censored paths for every book with day trades."""
    components=a.group(t['components'],'book part kind sale')
    count,filled,censored=0,0,0
    for (name,p,kind,sale),q in components.items():
        entries=q['n']
        end=sale=='RIGHT_EDGE'
        assert entries>=max(q['dates'],q['tickers'])>=1
        check(q['fee'],UNIT*COST*(1 if end else 2)*entries/17)
        if kind!='DAY':
            continue
        paths=[v for v in t['path'] if (v['book'],v['part'],v['sale'])==(name,p,sale)]
        assert entries==a.count(paths)
        check(total(paths,'net_sum'),17*q['net'])
        assert a.count(paths,'holding_n')==entries*int(not end)
        for v in paths:
            assert 0<=v['positive_sum']<=v['n'] and v['positive_n']==v['n']
            if not v['early']:
                assert v['pre_open_sum']==0
            check(v['before_sum'],sum(v[k+'_sum'] for k in a.LEGS))
        count+=1
        filled+=entries
        censored+=entries*int(end)
    assert a.count(t['path'])==filled and a.count(t['timing'],'hold_minutes_n')==filled-censored
    return dict(groups=count,buys=filled,censored=censored)


def composition(t,check):
    """No phantom requests, purchases or changes to the common payment ledger."""
    clock=a.group(t['clock'],'book part')
    for (name,p),state in clock.items():
        if name in ('REF118','E_REF') or not name.startswith('E_'):
            continue
        day=name[2:]
        comp=[q for q in t['composition'] if (q['book'],q['part'])==(day,p)]
        base=clock[day,p]
        evening=clock['E_REF',p]
        check(total(comp,'net'),state['entry_net']-base['entry_net']-evening['entry_net'])
        for kind,b in [('DAY',day),('NIGHT','E_REF')]:
            section=[q for q in comp if q['kind']==kind]
            for k,side in [(name,'combined'),(b,'alone')]:
                rows=[r for r in t['delay'] if (r['book'],r['part'],r['kind'])==(k,p,kind)]
                assert a.count(rows)==a.count(section)
                reasons={r['reason'] for r in rows}|{r[side] for r in section}
                for reason in reasons:
                    assert a.count([r for r in rows if r['reason']==reason])==a.count(
                        [r for r in section if r[side]==reason])
    for q in t['reserve']:
        assert 0<=q['different']<=q['accepted']<=q['n']
        assert q['wanted']==(q['n'] if q['reason'] in FILLED else 0)
        assert q['wanted']==q['strict']+q['denied']
        if not q['accepted']:
            assert not q['reserve_denied'] and not q['need_full']


def reconciliation(t,check):
    shifts=a.group(t['differences'],'a b part')
    components=a.group(t['clock'],'book part')
    for a0,b in PRIMARY+AUX:
        total_row=shifts[a0,b,'R']
        for field in ('net','gross','fee','rf','xs','k','entry_net','transfer'):
            check(total_row[field],sum(shifts[a0,b,part][field] for part in ('R1','R2')))
        for p in ('R1','R2'):
            rows=[row for row in t['moves'] if (row['a'],row['b'],row['part'])==(a0,b,p)]
            for row in rows:
                assert row['state'] in ('COMMON','MOVED','LOST','ADDED')
                check(row['plus']-row['minus'],row['net'])
            for name,key,exclude in ((a0,'plus','LOST'),(b,'minus','ADDED')):
                c=components[name,p]
                check(total(rows,key),c['entry_net'])
                assert a.count([v for v in rows if v['state']!=exclude])==c['n']
            removed=total(rows,'out_common_5')+total(rows,'out_unique_5')
            check(shifts[a0,b,p]['k'],shifts[a0,b,p]['entry_net']-removed)
    return dict(primary=len(PRIMARY),extra=len(AUX))


def inspect(t):
    checks=0
    worst=D(0)
    def check(left,right):
        nonlocal checks,worst
        gap=abs(D(left)-D(right))
        assert gap<D('2e-12'),(left,right)
        checks+=1
        worst=max(worst,gap)
    paths=gap_paths(t,check)
    composition(t,check)
    money=reconciliation(t,check)
    return dict(money=money,paths=paths,checks=checks,worst=str(worst))
