"""Reconstruct common strata independently from control fills, then leave out years and symbols."""
from collections import defaultdict, Counter
from math import fsum,log
import numpy as np
import pandas as pd
from candidate.agreement import RANGES,PAIRS,positions,digest,auxiliary,part,blocked
from candidate.support import Case,screen
from candidate.numbers import near,YEARS
from capital05_money import WEIGHT
from r05_adapter import require,PAPERS


def comparison(kept,prefix,idea):
    def book(k):
        return dict(kept[prefix+k],opportunity=kept[k]['opportunity'])
    return book(idea),book(PAIRS[idea])


def eligibility(idea,center,ref):
    left,busy = positions(center)
    right,_ = positions(ref)
    by = {q:[] for q in RANGES}
    base = center['opportunity']
    lookup = {(r.ticker,r.date):r for r in base.itertuples() if r.t and r.k}
    for key,(order,t) in right.items():
        p,d,night = key
        if night or t is None:
            continue
        row = lookup[p,d]
        if (idea=='C' and row.t==4) or blocked(busy,p,order.known):
            continue
        fill = left.get(key,(None,None))[1]
        if fill is None and row.rule=='ELIGIBLE':
            continue
        if fill is not None:
            require(fill.vhod==t.vhod and row.rule=='ELIGIBLE','control fill')
        by[part(d)].append(Case(d,p,row.t,(row.depth,row.gap,row.breadth,row.amplitude),
                               fill is not None,float(t.rezultat)/WEIGHT))
    return by


def coverage(meta):
    info = {k:v for k,v in meta.items() if k not in ('raw','matched','loss')}
    for j,key in enumerate(('no','yes')):
        for kind in ('raw','matched'):
            info.update({key+'_'+kind+'_'+field:n for field,n in meta[kind][j].items()})
        info[key+'_loss'] = meta['loss'][j]
    return info


def test(kept,prefix,idea,effects):
    center,ref = comparison(kept,prefix,idea)
    summary = digest(idea,center,ref,bool(prefix))
    cases = eligibility(idea,center,ref)
    original,omit,flow = [],[],[]
    for region,info in summary.items():
        entries = cases[region]
        group = info['coverage']
        require(screen(entries)==group,'control classification')
        row = dict(part=region,structural_net=info['structural_net'],replacement=info['replacement'],
                   **coverage(group))
        if prefix:
            for tag,counts in info['changes'].items():
                row.update({tag+'_'+k:n for k,n in counts.items()})
        original.append(row)
        for key,n in info['flow'].items():
            flow.append(dict(part=region,reason=key,n=n))
        effect = effects.loc[effects.part==region]
        full = fsum(effect.net)/17
        for key in [str(y) for y in YEARS if (y<2019)==(region=='R1')]+list(PAPERS):
            subset = [q for q in entries if q.paper!=key and q.date[:4]!=key]
            leaving = effect.loc[(effect.year==key)|(effect.t==key)]
            omit.append(dict(part=region,excluded=key,net=full-fsum(leaving.net)/17,
                             x=(fsum(effect['xs'])-fsum(leaving['xs']))/17,**coverage(screen(subset))))
    return {'support':pd.DataFrame(original),'exclusions':pd.DataFrame(omit),'funnel':pd.DataFrame(flow)}


def earlier(kept,prefix):
    """Cost of observing t+1 only for aligned fills, excluding expiry, occupancy and edge."""
    def take(name):
        return dict(kept[prefix+name],opportunity=kept[name]['opportunity'])
    a,b = take('AD'),take('AI')
    ad,ai = positions(a)[0],positions(b)[0]
    items = defaultdict(list)
    for u,v in zip(a['opportunity'].itertuples(),b['opportunity'].itertuples()):
        require((u.ticker,u.date,u.t)==(v.ticker,v.date,v.t),'first eligible crossing')
        if not v.t:
            continue
        key = u.ticker,u.date,False
        q,t = ad.get(key,(None,None))
        s,w = ai.get(key,(None,None))
        net = (t.rezultat if t else 0.)-(w.rezultat if w else 0.)
        gain = 0.
        if t and w:
            require(t.vhod>w.vhod and (t.vyhod==w.vyhod or
                    pd.isna(t.vyhod) and pd.isna(w.vyhod)),'sale clock')
            gain = WEIGHT*log(w.cena_vhoda/t.cena_vhoda)
            near(net,gain)
            tag = 'PRICE'
        elif q is None:
            tag = u.rule
        else:
            tag = 'AD_'+q.result+'_AI_'+(s.result if s else v.rule)
        if v.t==10:
            require(q is None and u.rule=='EDGE','t=10')
        items[part(v.date),tag].append((v.date,v.ticker,net,gain))
    return pd.DataFrame([dict(part=r,reason=k,n=len(rows),dates=len({q[0] for q in rows}),
        tickers=len({q[1] for q in rows}),net=fsum(q[2] for q in rows)/17,price=fsum(q[3] for q in rows)/17)
        for (r,k),rows in sorted(items.items())],columns='part reason n dates tickers net price'.split())


def market(kept,prefix):
    def take(name):
        return dict(kept[prefix+name],opportunity=kept[name]['opportunity'])
    summary = auxiliary(take('C'),take('CM'))
    return pd.DataFrame([dict(part=r,state=k,status=item['coverage'],**fields)
                         for r,item in summary.items() for k,fields in item.items() if k!='coverage'])


def opportunity(rows):
    by = rows.assign(part=np.where(rows.date<'2019','R1','R2')).groupby(['part','rule','t'])
    return by.agg(n=('ticker','size'),dates=('date','nunique'),tickers=('ticker','nunique'),
         own_complete=('own_full','sum'),peers_complete=('peers_full','sum'),edge=('structural','sum'),
         changed=('diff_signal','sum'),different_entry=('diff_target','sum')).reset_index()


def change(tables,a,b):
    def orders(k):
        return positions(tables[k])[0]
    left,right = orders(a),orders(b)
    shifts = defaultdict(list)
    for key in sorted(left.keys()|right.keys()):
        l,x = left.get(key,(None,None))
        r,y = right.get(key,(None,None))
        if not x and not y:
            continue
        if x and y:
            same = x.vhod==y.vhod and (x.vyhod==y.vyhod or pd.isna(x.vyhod) and pd.isna(y.vyhod))
            state = 'COMMON' if same else 'MOVED'
            if same:
                near(x.rezultat,y.rezultat)
        else:
            state = 'ADDED' if x else 'LOST'
        name = (part(key[1]),key[2],state,l.result if l else 'NO_ORDER',r.result if r else 'NO_ORDER')
        shifts[name].append((key[1],key[0],x.rezultat if x else 0.,y.rezultat if y else 0.))
    rows = []
    for (region,night,state,q,z),values in shifts.items():
        left_sum,right_sum = [fsum(v[j] for v in values)/17 for j in (2,3)]
        rows.append((region,night,state,q,z,len(values),len({v[0] for v in values}),
            len({v[1] for v in values}),left_sum,right_sum,left_sum-right_sum))
    return pd.DataFrame(rows,columns='part night state left right n dates tickers plus minus net'.split())


def combine(tables,name):
    """E_name versus the two isolated constituents together, by exact fill key."""
    baseline = {}
    for book in [name,'E_REF']:
        part_book = positions(tables[book])[0]
        require(not baseline.keys()&part_book.keys(),'ambiguous constituents')
        baseline.update(part_book)
    joined = positions(tables['E_'+name])[0]
    require(set(joined)==set(baseline),'altered opportunity set')
    bins = defaultdict(list)
    for key in sorted(joined):
        l,x = joined[key]
        r,y = baseline[key]
        if x and y:
            require(x.vhod==y.vhod,'entry shift')
            near(x.rezultat,y.rezultat)
        group = (part(key[1]),key[2],l.result,r.result)
        bins[group].append((key[0],key[1],float(x.rezultat if x else 0.)-float(y.rezultat if y else 0.)))
    return pd.DataFrame([(r,night,a,b,len(q),len({v[1] for v in q}),len({v[0] for v in q}),
                           fsum(v[2] for v in q)/17) for (r,night,a,b),q in bins.items()],
                        columns='part night combined alone n dates tickers net'.split())
