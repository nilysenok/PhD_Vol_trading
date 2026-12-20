"""Reconcile purchased support against independent request times and trade results."""
from collections import defaultdict, Counter
from dataclasses import replace
from itertools import combinations
from math import fsum

import numpy as np
import pandas as pd

from candidate.agreement import positions,part
from candidate.numbers import near,YEARS
from candidate.support import Case
from r05_adapter import PAPERS,require
from s503.coverage import CONTROLS,ORDER,matched,evaluate
from s503.schema import PAIRS
from study.support import coverage
from study03.paths import diagnostics


def flat(info):
    top=coverage(info)
    ratio=top.pop('ratio')
    top['num'],top['den']=ratio if ratio else (None,None)
    return top


def cache(book):
    out={}
    for p,s in book['requests'].loc[book['requests'].entry.notna()].groupby('ticker'):
        s=s.sort_values('known')
        out[p]=(s.known.to_numpy('datetime64[ns]').view('int64'),
                s.exit.fillna(pd.Timestamp.max).to_numpy('datetime64[ns]').view('int64'))
    return out


def occupied(calendar,p,now):
    if p not in calendar:
        return False
    start,end=calendar[p]
    i=np.searchsorted(start,now.value,side='left')
    return bool(i and end[i-1]>=now.value)


def category(item,key,idea,books,busy):
    p,d,_=key
    base=CONTROLS[idea]
    frames=[base,idea]+([idea+'R'] if idea in ORDER else [])
    orders={k:books[k].get(key,(None,None)) for k in frames}
    for k,(order,trade) in orders.items():
        require((order is not None)==(item.decisions[k].status=='ELIGIBLE'),'decision vs order')
    initial,ref=orders[base]
    if initial is None:
        return 'BASE_'+item.decisions[base].status,None
    if ref is None:
        return 'CONTROL_'+initial.result,None
    for name,(order,trade) in orders.items():
        if occupied(busy[name],p,initial.known):
            return 'PRIOR_'+name,None
        if not order:
            continue
        if trade is None:
            return name+'_'+order.result,None
        require((order.known,order.target,trade.vhod,trade.cena_vhoda)==
                (initial.known,initial.target,ref.vhod,ref.cena_vhoda)
                and (trade.vyhod==ref.vyhod or pd.isna(trade.vyhod) and pd.isna(ref.vyhod)),
                'price or holding period')
        near(trade.rezultat,ref.rezultat)
    f=item.facts
    state=(f.depth,f.zone)
    if idea=='CP':
        if f.grid!='BOTH':
            return f.grid,None
        state+=(int(f.word[::-1].index('D')>f.word[::-1].index('L')),)
    left=bool(orders[idea][1])
    reason='DIRECT' if left else ('REVERSE' if idea in ORDER else 'DECLINED')
    return reason,Case(d,p,f.t,state,left,float(ref.rezultat))


def classify(signals,books,busy,idea):
    """Count all failures once, and keep actual market earnings of the affected paths."""
    by=defaultdict(dict)
    funnel=defaultdict(list)
    tags=[idea,CONTROLS[idea]]+([idea+'R'] if idea in ORDER else [])
    for (day,p),item in signals.items():
        d=day.isoformat()
        r=part(d)
        key=p,d,False
        why,row=category(item,key,idea,books,busy)
        if row:
            by[r][key]=row
        amounts=[books[k].get(key,(None,None))[1] for k in tags]
        funnel[r,why].append((d,p,*(x.rezultat if x else None for x in amounts)))
    paths=[]
    for (r,why),g in sorted(funnel.items()):
        rec=dict(part=r,reason=why,n=len(g),dates=len({q[0] for q in g}),tickers=len({q[1] for q in g}))
        for i,k in enumerate(['side','base','reverse'][:len(tags)],2):
            vals=[x[i] for x in g if x[i] is not None]
            rec[k+'_n']=len(vals)
            rec[k+'_net']=fsum(vals)/17
        paths.append(rec)
    for k,col in zip(tags,['side','base','reverse']):
        for region in ('R1','R2'):
            trades=[v.rezultat for key,(_,v) in books[k].items() if v and not key[2] and part(key[1])==region]
            selected=[q for q in paths if q['part']==region]
            near(fsum(q[col+'_net'] for q in selected),fsum(trades)/17)
            require(sum(q[col+'_n'] for q in selected)==len(trades),'trade counts')
    return by,paths


def losses(cases,spread,region):
    years=[str(y) for y in YEARS if (y<2019)==(region=='R1')]
    effect=spread.loc[spread.part==region]
    axis=set(zip(effect.year,effect.t))
    require(len(effect)==len(axis) and axis=={(y,t) for y in years for t in PAPERS},
            'incomplete leave-one-out panel')
    for key in years+list(PAPERS):
        leave=[q for q in cases if q.paper!=key and q.date[:4]!=key]
        included=effect.loc[(effect.year!=key)&(effect.t!=key)]
        yield dict(part=region,excluded=key,net=fsum(included.net)/17,x=fsum(included['xs'])/17,
                   **flat(matched(leave)))


def spread(panel,a,b):
    x,y=panel[a],panel[b]
    require(x[['year','t']].equals(y[['year','t']]),'ticker-year axis')
    frame=x[['year','t']].copy()
    frame['part']=np.where(frame.year<'2019','R1','R2')
    for field in ('net','xs'):
        frame[field]=x[field]-y[field]
    return frame


def reduce(panel,kept,signals):
    output=defaultdict(list)
    reference=evaluate(signals,kept)
    indexed={name:positions(v)[0] for name,v in kept.items()}
    for prefix in ('','E_'):
        def select(d):
            return {k.removeprefix(prefix):v for k,v in d.items() if k.startswith('E_')==bool(prefix)}
        books=select(indexed)
        busy={name:cache(b) for name,b in select(kept).items()}
        lists={}
        def register(name,control,mode,region,cases,summary,**counts):
            title=prefix+name+('' if mode=='base' else '_'+mode)
            expected=reference[prefix+name+'_'+region][mode]
            require(matched(cases)==expected,'coverage '+title)
            output['support'].append(dict(book=title,part=region,**counts,**flat(expected)))
            delta=spread(panel,prefix+summary,prefix+control)
            for row in losses(cases,delta,region):
                if mode!='base':
                    row.pop('net')
                    row.pop('x')
                output['exclusions'].append(dict(book=title,**row))
        for idea,parent in CONTROLS.items():
            samples,paths=classify(signals,books,busy,idea)
            lists[idea]=samples
            output['funnel'].extend(dict(book=prefix+idea,**q) for q in paths)
            for region in ('R1','R2'):
                flow={q['reason']:q['n'] for q in paths if q['part']==region}
                require(flow==reference[prefix+idea+'_'+region]['flow'],'exclusion accounting')
                rows=list(samples[region].values())
                other=idea+'R' if idea in ORDER else parent
                register(idea,other,'base',region,rows,idea)
                if idea in ORDER:
                    detail=[]
                    for key,q in samples[region].items():
                        w=signals[pd.Timestamp(key[1]).date(),key[0]].facts.word
                        detail.append(replace(q,layers=(*q.layers,*(w.count(v) for v in PAIRS[idea]))))
                    register(idea,other,'visits',region,detail,idea)
                if idea=='CP':
                    for flag,label in enumerate(('reverse','direct')):
                        register(idea,other,label,region,[q for q in rows if q.layers[-1]==flag],idea)
        for a,b in combinations(PAIRS,2):
            for region in ('R1','R2'):
                x,y=lists[a][region],lists[b][region]
                pair,mix=[],Counter()
                for key in x.keys()&y.keys():
                    f,g=x[key],y[key]
                    require(f.stratum==g.stratum,'pair time or price')
                    near(f.money,g.money)
                    mix[f.allowed,g.allowed]+=1
                    if f.allowed!=g.allowed:
                        pair.append(f)
                register(a+'_'+b,b,'base',region,pair,a,left=mix[True,False],right=mix[False,True],
                         both=mix[True,True],neither=mix[False,False])
    require(len(output['support'])==60 and len(output['exclusions'])==1230,'full coverage')
    return dict({k:pd.DataFrame(v) for k,v in output.items()},**diagnostics(signals,indexed))
