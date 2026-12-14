"""C126 independent attribution of rights and actual entry days only."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import fsum

import pandas as pd

from analiz124_effects_check import EPS, pair, primary, require, support

GROUPS = (('AGE','OLDUP','PRICEUP'), ('SELL','OLDDOWN','PRICEDOWN'), ('LAG','OLDLAG'))


def signed(a,n):
    x = Fraction(a)
    return '+' if x > 0 else '-' if x < 0 else 'balanced' if n else 'empty'


def sign(row):
    if row.reason in ('base','sell'):
        return '+' if row.reason == 'base' else '-'
    z = json.loads(row.stats)
    return signed(z['A'],z['n'])


def actions(name, frame, data, detail):
    trades = {(r.ticker,r.vhod.normalize()):r for r in data['trades'].itertuples()}
    require(len(trades)==len(data['trades']),'same-day new entry')
    data['fills'] = trades
    data['extra'] = {}
    if name.startswith('REF118'):
        return
    selected = {(r.ticker,r.decision_time.normalize()) for r in frame['decisions'].itertuples() if r.selected}
    rows = {(r.ticker,pd.Timestamp(r.day)):r for r in frame['evening'].itertuples()}
    ordered = defaultdict(list)
    for t,d in sorted(rows):
        ordered[t].append(d)
    loc = {(t,d):i for t,days in ordered.items() for i,d in enumerate(days)}
    observed = set()
    for key,row in rows.items():
        if key[1].year < 2015:
            continue
        if row.reason in ('extra','base'):
            observed.add(key)
        if row.reason == 'extra':
            z = json.loads(row.stats)
            group = tuple(z.get('group',()))
            require(list(group)==sorted(set(group)) and key[0] not in group,'invalid cohort')
            data['extra'][key] = (pd.Timestamp(z['s']),group)
    require(observed==data['signals'],'wrong right type')

    def describe(k):
        source = 'E' if k in data['extra'] else 'B' if k in observed else 'N'
        status = 'F' if k in trades else 'S' if k in selected else 'R' if k in observed else 'N'
        return sign(rows[k])+source+status

    seen, exits = Counter(), []
    for key,(s,group) in data['extra'].items():
        t,d = key
        i = loc[key]
        require(i >= 3, 'missing four dates')
        r,p,u,_ = ordered[t][i-3:i+1]
        z = json.loads(rows[key].stats)
        require(s==(r if name.startswith('OLD') else p) and pd.Timestamp(z['u'])==u,'anchor date')
        require(r.year >= 2015 and all((b-a).days<=4 for a,b in ((r,p),(p,u),(u,d))),'history')
        require(sign(rows[t,s])==signed(z['a'],z['count']),'anchor sign')
        zero = sign(rows[key])
        require(zero in ('empty','balanced'),'non-zero extra')
        tags = [str(d.year),str((d-s).days),zero,sign(rows[t,s]),','.join(group) or '.']
        seen['/'.join(tags+[describe((t,q)) for q in (r,p,u,d)])] += 1
        if (t,u) in trades:
            at = trades[t,u].vyhod
            if pd.notna(at) and u < at.normalize() < d and (t,at.normalize()) not in rows:
                exits.append([t,str(u.date()),at.isoformat(),str(d.date())])
    detail.update(rights=dict(seen),raw_exits=sorted(exits))


def sync_components(days,extra):
    joint = set(days.loc[days.net < 0].groupby('den').size().loc[lambda s:s>=3].index)
    values = []
    for t,part in days.groupby('ticker'):
        span = extra['drawdowns'][t]
        keep = (part.den > pd.Timestamp(span['start'])) & (part.den <= pd.Timestamp(span['end']))
        values.extend(part.loc[keep & part.den.isin(joint),'net'])
    return [fsum(x for x in values if x>0),fsum(x for x in values if x<0)]


def new_money(data,days):
    records = [tr for k,tr in data['fills'].items() if k in data['extra']]
    by_symbol = {t:g.sort_values('den').set_index('den') for t,g in days.groupby('ticker')}
    fees, rates = [], []
    for tr in records:
        calendar = by_symbol[tr.ticker]
        start = tr.vhod.normalize()
        stop = tr.vyhod.normalize() if pd.notna(tr.vyhod) else calendar.index.max()
        part = calendar.loc[start:stop]
        require(abs(fsum(part.net)-tr.rezultat)<=EPS,'whole campaign mismatch')
        fees.extend(part.komissiya)
        rates.extend(part.rf)
    return [len(records),fsum(t.rezultat for t in records),fsum(fees),fsum(rates),
            fsum(t.rezultat-t.rest for t in records),fsum(t.rest for t in records)]


def split(a,b,groups):
    buckets = defaultdict(list)
    for k in a['fills'].keys() | b['fills'].keys():
        left,right = a['fills'].get(k),b['fills'].get(k)
        if left is not None and right is not None:
            require((k in a['extra'])==(k in b['extra']),'common source type')
            kind = 'extra' if k in a['extra'] else 'base'
            sa,ga = a['extra'].get(k,(k[1],()))
            sb,gb = b['extra'].get(k,(k[1],()))
            label = '/'.join(['common',kind,'same' if sa==sb else 'different',
                              'same' if ga==gb else 'different'])
        else:
            own,other,side = (a,b,'a') if left is not None else (b,a,'b')
            label = '/'.join([side, 'extra' if k in own['extra'] else 'base',
                              'yes' if k in other['signals'] else 'no'])
        buckets[label].append((left,right))
    result = {}
    for key,rows in buckets.items():
        result[key] = [len(rows)]+[fsum(getattr(x[i],attr) for x in rows if x[i] is not None)
                                   for attr in ('rezultat','rest') for i in (0,1)]
    for prefix,kind in [('a','candidate'),('b','control'),('common','common')]:
        part = [r for label,r in result.items() if label.startswith(prefix+'/')]
        for i,k in enumerate(('n','a','b','a_rest','b_rest')):
            require(abs(fsum(r[i] for r in part)-groups[kind][k])<=EPS, 'split sum')
    return result


def direct(a,b):
    return (a['fills'].keys() & a['extra'].keys())-b['extra'].keys()


def criteria(name,books,refs,fx):
    a = books[name]
    rules = dict(nonempty=all(books[k]['tr']>0 for k in [name]+refs),
                 X=a['X']>EPS,K=a['K']>EPS,new_net=fx['new'][1]>EPS,new_K=fx['new'][5]>EPS)
    for k in refs:
        for metric in ('X','K'):
            rules['vs_'+metric+'_'+k] = a[metric]-books[k][metric] > EPS
    if name.endswith('-3'):
        rules['sync_dd'] = a['sync_dd'] >= books[refs[0]]['sync_dd']-EPS
    sets = [fx['n1'],fx['n2'],*fx['n3'].values()]
    supported = all(x>=y for group in sets for x,y in zip(group,(20,5,20,5)))
    verdict = 'INCONCLUSIVE' if not supported else 'PASS' if all(rules.values()) else 'FAIL'
    return rules,supported,verdict


def compare(books,tables):
    effects, details = {}, {}
    for s in ('S5','S6'):
        ref,ctrl = 'REF118-'+s,'CTRL-'+s
        base = tables[ref]
        for num,family in enumerate(GROUPS,1):
            name = s+'-'+str(num)
            a = tables[name]
            matched,*variants = [k+'-'+s for k in family]
            refs = [ref,matched]+variants
            for key in [name]+refs:
                x = tables[key]
                require(x['signals']-x['extra'].keys()==base['signals'],'baseline event loss')
            b = tables[matched]
            require(a['extra'].keys() <= b['extra'].keys(),'matched control nesting')
            sets = dict(n1=direct(a,base),n2=direct(b,a))
            sets.update({k:direct(a,tables[k]) | direct(tables[k],a) for k in variants})
            pairs = {k:pair(a['trades'],tables[k]['trades']) for k in refs+[ctrl]}
            fx = dict(n1=support(sets['n1']),n2=support(sets['n2']),
                      n3={k:support(sets[k]) for k in variants},new=a['new'],
                      split={k:split(a,tables[k],pairs[k]) for k in refs})
            require(len(sets['n1'])==fx['new'][0],'new cohort')
            economic,supported,status = criteria(name,books,refs,fx)
            p = primary(a['metrics'],tables[ctrl]['metrics'],s)
            keys = {k:sorted((t,str(d.date())) for t,d in group) for k,group in sets.items()}
            details[name] = dict(pairs=pairs,primary=p,economic=economic,supported=supported,
                                 eligible=all(p.values()) and status=='PASS',status=status,analysis=keys)
            effects[name] = fx
    return effects,details
