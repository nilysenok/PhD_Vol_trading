"""Reconcile observed controls, prices and common support on saved decisions only."""
from collections import Counter,defaultdict
from itertools import combinations
from math import fsum,log

import numpy as np
import pandas as pd

from candidate.agreement import positions,part
from candidate.numbers import near,YEARS
from candidate.support import Case
from r05_adapter import PAPERS,require
from s502.coverage import CONTROLS,compare,head_to_head
from s502.exact import matched
from s502.schema import PAIR
from study.support import coverage


def flat(info):
    top=coverage(info)
    ratio=top.pop('ratio')
    top['num'],top['den']=ratio if ratio else (None,None)
    return top


def votes(before,now,common,joined,left):
    require(0<=before<65536 and 0<=now<65536,'voter masks')
    count=lambda x:bin(x).count('1')
    a,b=count(before),count(now)
    require(count(before&now)==common and count(now&~before)==joined and count(before&~now)==left and
            max(0,a+b-16)<=common<=min(a,b) and b==a-left+joined,'voter identity')
    return a,b


def previous(context):
    base=['previous_n','previous_first','previous_last','previous_flat']
    prior=context[['date',*base]].drop_duplicates()
    require(len(prior)==context.date.nunique(),'different previous day by stock')
    n=prior.previous_n
    require(((n<=54)&(n>=0)).all() and (prior.previous_first==0).equals(n==0)
            and (prior.previous_last==0).equals(n==0),'previous grid')
    prior=prior.assign(part=np.where(prior.date<'2019','R1','R2'),
                       monday=pd.to_datetime(prior.date).dt.weekday==0)
    return prior.groupby(['part','monday',*base]).size().reset_index(name='dates')


def eligibility(key,v,idea,centre,control,cache):
    """Independent classification from the request and fill labels, not the screening flags."""
    p,d,_=key
    f=v.facts
    signal=v.decisions[idea]
    rule=v.decisions[CONTROLS[idea]].status
    order,b=control.get(key,(None,None))
    intent,a=centre.get(key,(None,None))
    require((intent is not None)==(signal.status=='ELIGIBLE') and
            (order is not None)==(rule=='ELIGIBLE'),'decision vs order')
    if not order:
        return 'BASE_'+rule,None
    if b is None:
        return 'CONTROL_'+order.result,None
    # At equal timestamps, a sale has not released the slot yet.
    times=cache.get(p)
    if times is not None:
        i=np.searchsorted(times[0],order.known.value,side='left')
        if i and times[1][i-1]>=order.known.value:
            return 'PRIOR_POSITION',None
    if intent and a is None:
        return 'CENTRE_'+intent.result,None
    if a:
        require(a.vhod==b.vhod and a.cena_vhoda==b.cena_vhoda,'control price')
    layers=[f.depth,f.phase]
    if idea=='A':
        if f.automatic:
            return 'AUTOMATIC',None
        if not f.can_fail or not f.can_pass:
            return 'GRID_SINGLE_SIDE',None
    elif idea=='B':
        layers.append(f.upper_position)
    elif idea=='C':
        layers.append(f.width)
    return ('ACCEPT' if a else signal.status),Case(d,p,f.t,tuple(layers),bool(a),float(b.rezultat))


def inspect_samples(kept,signals,prefix,idea):
    a=kept[prefix+idea]
    b=kept[prefix+CONTROLS[idea]]
    report=compare(signals,idea,a,b,bool(prefix))
    left,_=positions(a)
    right,_=positions(b)
    cache={}
    for p,s in a['requests'].loc[a['requests'].entry.notna()].groupby('ticker'):
        s=s.sort_values('known')
        cache[p]=(s.known.to_numpy('datetime64[ns]').view('int64'),
                  s.exit.fillna(pd.Timestamp.max).to_numpy('datetime64[ns]').view('int64'))
    rows=defaultdict(dict)
    funnel=defaultdict(list)
    voters=defaultdict(list)
    for (date,p),v in signals.items():
        d=date.isoformat()
        r=part(d)
        key=p,d,False
        why,sample=eligibility(key,v,idea,left,right,cache)
        if sample:
            rows[r][key]=(why,sample)
        entry=tuple(m.get(key,(None,None))[1] for m in (left,right))
        amounts=tuple(x.rezultat if x else None for x in entry)
        funnel[r,why].append((d,p,*amounts))
        f=v.facts
        if idea=='C' and f.t and f.missing_votes==0:
            x,y=votes(f.before,f.now,f.common,f.joined,f.left)
            voters[r,f.common,x==y==9,v.decisions[idea].status].append((d,p,*amounts,x,y,f.joined,f.left))
    def sums(g):
        return dict(n=len(g),dates=len({x[0] for x in g}),tickers=len({x[1] for x in g}),
                    left_n=sum(x[2] is not None for x in g),right_n=sum(x[3] is not None for x in g),
                    left_net=fsum(x[2] for x in g if x[2] is not None)/17,
                    right_net=fsum(x[3] for x in g if x[3] is not None)/17)
    paths=[dict(part=r,reason=s,**sums(g)) for (r,s),g in sorted(funnel.items())]
    jumps=[dict(part=r,overlap=h,both_nine=z,reason=s,**sums(g),
                before=sum(x[4] for x in g),now=sum(x[5] for x in g),
                joined=sum(x[6] for x in g),left=sum(x[7] for x in g))
           for (r,h,z,s),g in sorted(voters.items())]
    for r,info in report.items():
        require({x['reason']:x['n'] for x in paths if x['part']==r}==info['flow'],'funnel mismatch')
        near(info['structural_net'],fsum(q['right_net'] for q in paths if
             q['reason'] in ('AUTOMATIC','GRID_SINGLE_SIDE') and q['part']==r))
    for book,column in ((a,'left_net'),(b,'right_net')):
        near(fsum(q[column] for q in paths),fsum(t.rezultat for order,t in positions(book)[0].values()
              if not order.night and t is not None)/17)
    return rows,report,paths,jumps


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


def materialize(output):
    fields='book part overlap both_nine reason n dates tickers left_n right_n left_net right_net before now joined left'
    columns=fields.split()
    data={k:pd.DataFrame(v) for k,v in output.items()}
    if 'votes' not in data:
        data['votes']=pd.DataFrame(columns=columns)
    require(list(data['votes'])==columns,'votes schema')
    return data


def reduce(panel,kept,signals):
    output=defaultdict(list)
    def remember(key,tag,items):
        for item in items:
            output[key].append(dict(book=tag,**item))
    for prefix in ('','E_'):
        by={}
        for idea,parent in CONTROLS.items():
            name=prefix+idea
            samples,report,paths,jumps=inspect_samples(kept,signals,prefix,idea)
            by[idea]=samples
            remember('funnel',name,paths)
            remember('votes',name,jumps)
            for region,info in report.items():
                for restricted in (False,True) if idea=='B' else (False,):
                    cases=[q for why,q in samples[region].values() if not restricted or why!='BELOW_RANGE']
                    expected=info['always_high' if restricted else 'coverage']
                    require(matched(cases)==expected,'common strata')
                    tag=name+('_high' if restricted else '')
                    data=dict(part=region,structural_net=info['structural_net'],**flat(expected))
                    if prefix and not restricted:
                        data['replacement']=info['replacement']
                        for label,counts in info['changes'].items():
                            data.update({label+'_'+k:n for k,n in counts.items()})
                    remember('support',tag,[data])
                    rows=list(losses(cases,spread(panel,name,prefix+parent),region))
                    if restricted:
                        # Only a matched subset of B vs BU. No separate trading path was executed.
                        for row in rows:
                            row.pop('net')
                            row.pop('x')
                    remember('exclusions',tag,rows)
        for a,b in combinations(PAIR,2):
            both=head_to_head(signals,kept,a,b,prefix)
            for region,v in both.items():
                cases=[]
                mix=Counter()
                for key in sorted(by[a][region].keys()&by[b][region].keys()):
                    x,y=by[a][region][key][1],by[b][region][key][1]
                    mix[x.allowed,y.allowed]+=1
                    if x.allowed!=y.allowed:
                        cases.append(Case(x.date,x.paper,x.slot,(*x.layers,*y.layers[2:]),x.allowed,x.money))
                groups={'LEFT':mix[True,False],'RIGHT':mix[False,True],
                        'BOTH':mix[True,True],'NEITHER':mix[False,False]}
                require(all(n==v['flow'].get(k,0) for k,n in groups.items()) and
                        matched(cases)==v['coverage'],'cross-centre coverage')
                name=prefix+a+'_'+b
                remember('support',name,[dict(part=region,**groups,
                    incomparable=v['flow'].get('INCOMPARABLE',0),**flat(v['coverage']))])
                remember('exclusions',name,losses(cases,spread(panel,prefix+a,prefix+b),region))
    require(len(output['support'])==36 and len(output['exclusions'])==18*(7+2*17),'coverage output')
    return materialize(output)
