"""Reweight the purchases on each observed support. No raw campaigns."""
from collections import defaultdict, Counter
from decimal import Decimal as D
from itertools import product
from . import groups as g
from . import peer607_conditions as c
from .ledger import MATCH,PARTS,ACTIVE,integer,numeric,bit
from .decisions import natural

PAIR=set((a,b,p) for a,b in MATCH for p in PARTS)
TAGS=(('free','blocked'),('same_buy','no_buy'))


def split(rows):
    by=defaultdict(list)
    for k,r in rows.items():
        assert k[:3] in PAIR
        by[k[:3]].append(r)
    return by


def mass_tags(tags,stats,counts,w,side,stage):
    assert set(tags)>={k for group in TAGS for k in group}
    for r in tags.values():
        n=natural(r['buys'])
        m=numeric(r['mass'])
        assert (n==0)==(m==0)
        g.labeled(counts,w,side,stage,n,r['mass'])
        d,p=natural(r['dates']),natural(r['papers'])
        assert max(d,p)<=n<=d*p and p<=17
        for outcome in g.MONEY:
            assert bool(r[outcome])==bool(m)
    for group in TAGS:
        part=[tags[k] for k in group]
        assert sum(integer(z['buys']) for z in part)==stats['buys']
        size=stats['mass']
        assert abs(sum(numeric(z['mass']) for z in part)-size)<=D('2e-12')
        for field in g.MONEY:
            if size:
                m=sum(numeric(q['mass'])*numeric(q[field]) for q in part if q[field])
                g.close(str(m/size),stats[field],field)


def compare_means(data,key,recon,counts,w,original,tags):
    for side,stage in product(g.SIDES,g.STAGES):
        loc=(*key,side,stage)
        r=data['means'][loc]
        stats=recon[side,stage]
        for field in ('buys','papers','mass'):
            assert natural(r[field])==stats[field]
        for field in c.USAGE:
            tag='raw_' if stage=='before' else ''
            assert natural(r[field])==natural(original[tag+side+'_'+field])
        for field in g.MONEY+g.FIELDS:
            g.close(r[field],stats[field],field)
        for field in g.FIELDS:
            q=data['distribution'][(*loc,field)]
            g.close(q['mean'],stats[field],field)
            levels=[q[k] for k in ('q10','q50','q90')]
            if stats['mass']:
                a,b,z=map(numeric,levels)
                assert a<=b<=z
            else:
                assert levels==['','','']
        mass_tags(tags[loc],stats,counts,w,side,stage)
    match=data['matched'][key]
    assert integer(match['weight'])==sum(w.values())==integer(original['weight'])
    for field in g.MONEY+g.FIELDS:
        x,y=[recon[s,'weighted'][field] for s in g.SIDES]
        diff=x-y if x is not None else None
        g.close(match[field],diff,field)
        if field in g.MONEY:
            for tag,z in [('D',diff),('m1',x),('m2',y)]:
                g.close(match[field+'_'+tag],z,field)


def evaluate(data,names):
    assert set(data['matched'])==PAIR
    strata=split(data['strata'])
    boundaries=defaultdict(dict)
    for key,v in data['boundaries'].items():
        boundaries[key[:5]][key[-1]]=v
    assert set(boundaries)==set(data['means'])
    rows=defaultdict(lambda:defaultdict(dict))
    for (a,b,part,omission,axis),record in data['sensitivity'].items():
        assert (a,b,part) in PAIR and axis in g.MONEY
        assert omission in set(ACTIVE[part])|names|{'all'}
        rows[a,b,part][axis][omission]=record
    total=Counter()
    examples={}
    for key in sorted(PAIR):
        a,b,part=key
        stages,counts,w=g.reconstruct(strata[key],names)
        by_axis=rows[key]
        results=c.axes(part,w,names,by_axis)
        original=by_axis['net']['all']
        assert integer(original['cells'])==sum(m>0 for m in w.values())
        compare_means(data,key,stages,counts,w,original,boundaries)
        for axis,(cases,slack) in results.items():
            ref=by_axis[axis]['all']
            assert integer(ref['weight'])==sum(w.values())
            assert set(cases)==set(ACTIVE[part])|names|{'all'}
            for sid,tag in zip(g.SIDES,('m1','m2')):
                g.close(ref['original_'+tag],stages[sid,'weighted'][axis],axis)
                q=data['support'][a,b,part,'D_'+sid]
                test=data['means'][a,b,part,sid,'kept']
                assert tuple(map(integer,(q['dates'],q['tickers'],q['keys'])))==tuple(
                    map(integer,(test['dates'],test['papers'],test['buys'])))
            for key2,(_,enough,signs) in cases.items():
                total['all']+=1
                total['enough']+=enough
                total['empty']+=not signs
                total['disagree']+=bool(signs and len(set(signs))>1)
            examples[f'D_{axis}:{a}~{b}:{part}']=dict(original=ref['original'],stable=ref['stable'],
                sign=ref['original_sign'],enough=cases['all'][1],weight=integer(ref['weight']),
                delta=slack,upper=ref['original_upper'])
    assert total['all']==1032 and len(examples)==48
    return dict(counts=dict(total),examples=examples)
