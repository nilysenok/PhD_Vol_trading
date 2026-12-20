"""Recompute the aggregate decision and sign tests on the predefined 25 comparisons."""
from collections import Counter
from decimal import Decimal as D
from itertools import product,combinations
from . import ledger as l
from . import decisions,annual,grid,effects,charges,years,paired607

num=l.numeric
size=decisions.natural


def elapsed(data):
    visits=decisions.checks(data)
    levels=decisions.funnel(data['funnel'])
    summary={}
    for (path,part,session),r in visits.items():
        assert r['unclosed']<=r['filled']<=r['selected']<=r['n']
        assert r['wait_n']<=r['allowed'] and r['paid_wait_n']<=r['filled']
        if session=='DAY':
            assert levels[path,part,'buy'][0]==r['filled']
            if path in l.CENTRES:
                summary[path+'/'+part]=[levels[path,part,s][0] for s in
                       ('ready','Q','right','free','submitted','buy','sold','prompt')]
    return dict(panels=len(visits),decisions=sum(r['n'] for r in visits.values()),events=summary)


def directions(rows):
    assert set(rows)==l.support()
    missing=Counter()
    for (a,b,part,stage),r in rows.items():
        n,d,t=map(size,(r['keys'],r['dates'],r['tickers']))
        assert max(d,t)<=n<=d*t and t<=17
        good=d>=20 and t>=5
        assert r['status']==('PASS' if good else 'INSUFFICIENT')
        if not good:
            missing[a[-1]]+=1
    return missing


def primary(scores,name):
    ref=scores['CTRL','normalized_cut_fullraw']
    r=scores['E_'+name,'primary']
    if not all(ref[k] and r.get(k) for k in ('mera','prosadka_pct')):
        return False
    return (bool(r['sharpe_ew']) and num(r['sharpe_ew'])>=D('1.5')
            and all(r[y] and num(r[y])>0 for y in l.YEARS)
            and num(r['mera'])<=num(ref['mera']) and num(r['prosadka_pct'])>=num(ref['prosadka_pct'])
            and bool(r['without_best5']) and num(r['without_best5'])>=1)


def component_signs(data,results):
    actual={}
    for (a,b,p,m) in annual.KEYS:
        s=data['omissions'][a,b,p,m,'Y','2015']['original']
        actual[annual.name((a,b,p,m))]=num(s)>0
    for key,v in results['examples'].items():
        actual[key]=num(v['sign'])>0 if v['sign'] else None
    for (a,p) in product(l.CENTRES,l.PARTS):
        for kind,name in [('DAY','day'),('prompt','prompt')]:
            q=data['amounts'][a,p,kind]
            actual[a+':'+p+':'+name+'_net']=num(q['daily_net'])>0
            actual[a+':'+p+':'+name+'_X']=num(q['daily_xs'])>0
        if a.startswith('E_'):
            actual[a+':'+p+':vs_REF']=num(data['evening'][a,p]['net_delta'])>0
    return actual


def verdict(data,matched):
    missing=directions(data['support'])
    observed=component_signs(data,matched)
    labels=l.conditions()
    assert set(observed)==set(labels)
    assert set(data['tests'])=={(v,k) for k,v in labels.items()}
    for key,value in observed.items():
        line=data['tests'][labels[key],key]
        assert line['passed']==('' if value is None else str(value))
    result={}
    for a in 'ABC':
        test=[k for k in observed if labels[k]==a]
        assert len(test)==(78 if a=='A' else 62)
        failures=sum(observed[k] is False for k in test)
        no_value=sum(observed[k] is None for k in test)
        unstable=sum(q['stable']=='False' for k,q in matched['examples'].items() if labels[k]==a)
        assert all(size(data['tests'][a,k]['missing'])==missing[a] and
                   size(data['tests'][a,k]['unstable'])==unstable for k in test)
        proceed=primary(data['scores'],a)
        assert not no_value or missing[a]
        decision=('INSUFFICIENT' if missing[a] else
                  'REJECT' if failures or unstable or not proceed else 'CONTINUE')
        assert {data['tests'][a,k]['stage'] for k in test}=={decision}
        result[a]=dict(decision=decision,failed=failures,empty=no_value,primary=proceed,
                       unstable=unstable,missing=missing[a])
    return result


def funding(data,check):
    paths=data['ranked']
    effects.indexed(paths)
    effects.comparison(paths,data['effects'],check)
    for k in l.PATHS:
        # A separate rank is used in each period.
        effects.by_part(paths[k,'R1'],paths[k,'R2'],paths[k,'R'],check)
    for k,r in data['entry_bridge'].items():
        for field,u,v,d in effects.fixed(r):
            check.money(v-u,d)
    assert set(data['threshold'])==set(product(l.PATHS[1:],charges.PART))
    for row in data['threshold'].values():
        effects.need(row,check)
    for (idx,p),r in data['C'].items():
        effects.limit(r,check)
        path=l.PATHS[size(idx)]
        peer=data['days'][path,'all' if p=='R' else 'year',p]
        for field in ('net','rf','fee','u','xs'):
            check.close(num(peer[field]),num(r[field]),17)
    assert set(data['C'])==set(product(map(str,range(25)),('R',*l.YEARS)))
    return dict(status=dict(Counter(q['status'] for q in data['entry_bridge'].values())))


def all_signs(data,tickers,check):
    records=data['omissions']
    expected={(*key,axis,v) for key in annual.KEYS for axis,names in [('Y',l.YEARS),('P',tickers)]
              for v in names}
    assert set(records)==expected
    vectors=annual.collect(records)
    pairs,disagreement=grid.pairs(data['pairs'].values(),records)
    results=grid.verify(data['masks'].values(),vectors,pairs,None)
    assert len(results)==200
    groups={'only_a','only_b','rank','common','carry'}
    assert set(data['composition'])=={(*q,v) for q in pairs for v in groups}
    for key,r in pairs.items():
        for f in ('net','K'):
            values=[num(data['composition'][(*key,z)][f]) for z in groups]
            check.close(sum(values),num(r['delta_'+f]),100)
    for key in annual.KEYS:
        for axis,names in [('Y',l.YEARS),('P',tickers)]:
            active=[records[(*key,axis,v)] for v in names if axis=='P' or v in l.ACTIVE[key[2]]]
            total=sum(num(q['effect']) for q in active)
            for q in active:
                check.money(num(q['original']),total)
                check.money(num(q['remainder']),total-num(q['effect']))
    return dict(cases=len(vectors),masks=len(data['masks']),different=disagreement,
                minima={name:[min(q[i] for (g,k),q in results.items() if g==name) for i in range(3)]
                        for name in ('B7','B4')})


def overlap(data):
    expect={(str(i),str(j),p) for i,j in combinations(range(25),2) for p in charges.PART}
    for k in ('O','joint'):
        assert set(data[k])==expect
    assert {q[:3] for q in data['P']}==expect
    assert all(n==9 for n in Counter(q[:3] for q in data['P']).values())
    return dict(links=len(expect))


def assess(values):
    check=charges.Compare()
    assert set(values)==l.ALL
    sizes={k:len(v) for k,v in values.items()}
    assert all(sizes[k]==m for k,m in l.EXPECTED.items())
    result=dict(files=sizes,clock=elapsed(values))
    tickers,calendar=years.calendar(values,check)
    result['calendar']=calendar
    result.update(charges.verify(values,check))
    result['funding']=funding(values,check)
    result['joint']=overlap(values)
    result['annual']=all_signs(values,tickers,check)
    result['matching']=paired607.evaluate(values,tickers)
    result['outcome']=verdict(values,result['matching'])
    result['checks']=dict(check.counter)
    result['peak']=str(check.peak)
    return result
