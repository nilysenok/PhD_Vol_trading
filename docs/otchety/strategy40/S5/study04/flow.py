"""Rebuild common cells for each signed comparison and each exclusion."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from math import fsum
import pandas as pd
from candidate.agreement import positions
from candidate.numbers import YEARS
from r05_adapter import PAPERS,require
from s504.coverage import BASE,EXTRAS,LABELS,letters
from s504.settle import sample,effect
from s504.schema import DAY
from study.support import coverage
from study04.paths import diagnostics,integrate


def flat(info):
    top=coverage(info)
    for field in ('ratio','fresh','exact'):
        frac=top.pop(field)
        head='' if field=='ratio' else field+'_'
        top[head+'num'],top[head+'den']=frac if frac else (None,None)
    for name in ('prefix','within'):
        both=top.pop(name)
        for side,ratio in zip(('no','yes'),both or (None,None)):
            top[name+'_'+side]=str(Q(*map(int,ratio))) if ratio else None
    return top


def exposure(rows,signals,region):
    groups=defaultdict(lambda:[[],[]])
    for q in rows:
        require(q.part==region,'mixed parts')
        groups[q.stratum][int(q.allowed)].append(q)
    valid={k:x for k,x in groups.items() if all(x)}
    index=Counter()
    for q in rows:
        k=(q.paper,q.slot,int(q.allowed))
        index[k]+=1
    common=Counter()
    totals=defaultdict(list)
    for pair in valid.values():
        w=min(map(len,pair))
        for side,group in enumerate(pair):
            facts=[signals[pd.Timestamp(q.date).date(),q.paper].facts for q in group]
            for field in ('a','d'):
                totals[field,side].append(w*fsum(getattr(f,field) for f in facts)/len(facts))
            for q in group:
                common[q.paper,q.slot,side]+=1
    mass=sum(min(map(len,x)) for x in valid.values())
    top={k+'_'+tag:fsum(totals[k,i])/mass if mass else None
         for k in ('a','d') for i,tag in enumerate(('no','yes'))}
    for k in ('a','d'):
        top[k+'_gap']=top[k+'_yes']-top[k+'_no'] if mass else None
    return top,index,common,mass


def supports(rows,signals,region):
    info=effect(rows)
    stats,counts,common,mass=exposure(rows,signals,region)
    require(mass==info['weight'] and
            sum(common.values())==sum(x['n'] for x in info['matched']),'intersection')
    return dict(**stats,**flat(info)),counts,common


def losses(cases,panel,region,subject,comparison):
    years=[str(y) for y in YEARS if (y<2019)==(region=='R1')]
    a,b=panel[subject],panel[comparison]
    require(a[['year','t']].equals(b[['year','t']]),'ticker-year axis')
    subset=a.year.isin(years)
    require(set(zip(a.year[subset],a.t[subset]))=={(y,t) for y in years for t in PAPERS},
            'incomplete leave-one-out panel')
    for key in years+list(PAPERS):
        leave=[q for q in cases if q.paper!=key and q.date[:4]!=key]
        included=subset&(a.year!=key)&(a.t!=key)
        fields={col:fsum((a[col]-b[col])[included])/17 for col in ('net','xs')}
        yield dict(part=region,excluded=key,**fields,**flat(effect(leave)))


def reduce(panel,kept,signals,traces):
    output=defaultdict(list)
    indexed={name:positions(v) for name,v in kept.items()}
    for prefix in ('','E_'):
        scope={k:indexed[prefix+k] for k in DAY}
        evidence={k:traces[prefix+k] for k in DAY}
        for region in ('R1','R2'):
            selected={k:s for k,s in signals.items() if (k[0].year<=2018)==(region=='R1')}
            for label in LABELS:
                name=prefix+label
                parent=BASE[EXTRAS.get(label,label)]
                act=letters(label)
                choices=(parent,*act)
                cases=[]
                flow=defaultdict(list)
                for key,item in selected.items():
                    d,p=key
                    t=item.facts.t
                    ids=p,d.isoformat(),False
                    reason,case=(sample(key,item,label,scope,evidence) if t else ('BASE_NO_EVENT',None))
                    if case:
                        cases.append(case)
                    if t:
                        deals=[scope[k][0].get(ids,(None,None))[1] for k in choices]
                        amounts=[trade.rezultat if trade else None for trade in deals]
                    else:
                        amounts=[None]*len(choices)
                    flow[reason,t].append((d,p,*amounts))
                for (why,t),items in sorted(flow.items()):
                    record=dict(book=name,part=region,reason=why,t=t,n=len(items),
                                dates=len({q[0] for q in items}),tickers=len({q[1] for q in items}))
                    for j,term in enumerate(('base','left','right'),2):
                        amounts=[q[j] for q in items if j<len(q) and q[j] is not None]
                        record[term+'_n']=len(amounts)
                        record[term+'_net']=fsum(amounts)/17
                    output['funnel'].append(record)
                info,counts,common=supports(cases,signals,region)
                output['support'].append(dict(book=name,part=region,**info))
                for (p,t,side),n in sorted(counts.items()):
                    after=common[p,t,side]
                    output['attrition'].append(dict(book=name,part=region,ticker=p,t=t,
                        side=side,n=n,common=after,lost=n-after))
                a,b=prefix+act[0],prefix+(act[1] if len(act)==2 else parent)
                for left in losses(cases,panel,region,a,b):
                    output['exclusions'].append(dict(book=name,a=a,b=b,**left))
    require(len(output['support'])==100 and len(output['exclusions'])==2050,'support count')
    result={k:pd.DataFrame(v) for k,v in output.items()}
    if not output['attrition']:
        result['attrition']=pd.DataFrame(columns='book part ticker t side n common lost'.split())
    result.update(diagnostics(signals,kept))
    result['components']=integrate(kept,traces)
    return result
