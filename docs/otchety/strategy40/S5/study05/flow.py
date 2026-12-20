"""Common-support comparisons. Rebuild weights and all four cells in every exclusion."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
import json
from math import fsum,log
import pandas as pd
from r05_adapter import require
from s505.coverage import LABELS,MANDATORY,FOUR,MONEY,WIDE,matched,folds
from s505.proof import sample,approved
from s504.prefix import compare


def encode(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False)


def flat(info):
    supported=info['status']=='SUPPORTED'
    res={k:info[k] for k in ('cells','common','status','weight')}
    for k in ('raw','matched'):
        for i in range(4):
            for field in ('n','dates','tickers'):
                res[f'{k}{i}_{field}']=info[k][i][field] if len(info[k])>i else None
    deltas=info['deltas']
    require((deltas is None)==(not info['weight'])==(info['values'] is None),'empty effect')
    if not deltas:
        return dict(res,means=None,contrasts=None,prefix=None,within=None,contrast=None,
                    sign=None,fresh=None,exact=None,agreement=None)
    require(len(deltas) in (1,4) and len(info['values'])==len(info['matched']),'group effect')
    values=[tuple(map(Q,side)) for side in info['values']]
    primary=deltas[0]
    q=Q(*map(int,primary['ratios'][0]))
    require(bool(supported)==all(x['dates']>=20 and x['tickers']>=5 for x in info['matched']),
            'support')
    return dict(res,means=encode(info['values']),contrasts=encode(deltas),
                prefix=encode([str(x-y) for x,y,z in values]),
                within=encode([str(y-z) for x,y,z in values]),contrast=float(q),
                sign=primary['signs'][0],fresh=primary['signs'][1],exact=primary['signs'][2],
                agreement=all(d['agreement'] for d in deltas))


def layout(rows,signals,orders,name,n):
    groups=defaultdict(lambda:[[] for i in range(n)])
    totals=Counter()
    for r in rows:
        groups[r.cell][r.group].append(r)
        totals[r.p,r.t,r.group]+=1
    retained=Counter()
    stats=defaultdict(list)
    mass=0
    for sides in groups.values():
        w=min(map(len,sides))
        if not w:
            continue
        mass+=w
        for i,side in enumerate(sides):
            for r in side:
                retained[r.p,r.t,r.group]+=1
                f=signals[r.day,r.p].f
                req=orders[r.day,r.p,'AGAIN']
                trade=name[r.p,req.entry]
                amounts=dict(initial=f.initial,old=f.end,new=f.local_depth,
                             first_range=10000*(1-f.f/f.u),repeat_range=10000*(1-f.low_v/f.v),
                             lag=log(trade.cena_vhoda/f.z),bars=trade.barov)
                for k,v in amounts.items():
                    stats[k+str(i)].append(w*v/len(side))
    return mass,totals,retained,{k:fsum(v)/mass for k,v in stats.items()}


def profiles(signals,books):
    keys='part state t phase dips first_d old local record prior grid_w grid_v complete reason'.split()
    out=['n','dates','papers','filled','zero','missing','denied','initial','end','local_depth']
    by=defaultdict(list)
    for (d,p,kind),r in books['M'][0].items():
        if kind!='AGAIN':
            continue
        f=signals[d,p].f
        j=(f.dips&-f.dips).bit_length()
        when='BEFORE' if j in (1,2) else 'HOLD' if 3<=j<=6 else 'AFTER' if j else 'NONE'
        if r.state!='Y':
            when='NO_POSITION'
        region='R1' if d.year<2019 else 'R2'
        key=(region,r.state or '-',f.t,f.phase,when,j,f.old,f.local,f.record,
             'MISSING' if f.missing else 'AUTO' if f.w<=f.v else 'STRICT',
             f.grid_w,f.grid_v,not f.missing,r.result)
        by[key].append((d,p,f,r))
    records=[]
    for key,v in sorted(by.items()):
        complete=[r for d,p,r,o in v if not r.missing]
        records.append((*key,len(v),len({d for d,p,x,r in v}),len({p for d,p,x,r in v}),
            sum(pd.notna(r.entry) for d,p,x,r in v),sum(bool(x.zero) for d,p,x,r in v),
            sum(bool(x.missing) for d,p,x,r in v),sum(bool(x.bans) for d,p,x,r in v),
            fsum(x.initial for d,p,x,r in v),fsum(x.end for x in complete) if complete else None,
            fsum(x.local_depth for x in complete) if complete else None))
    return pd.DataFrame(records,columns=keys+out)


def summary_rows(rows,part,label,pre,index,trade,signals):
    name=pre+label
    n=4 if label in FOUR else 2
    params=dict(label=label,book=name,part='R'+str(part),combined=bool(pre),
                required=label in MANDATORY,sides=n)
    stats=matched(label,rows)
    mass,raw,common,layer=layout(rows,signals,index,trade,n)
    require(mass==stats['weight'] and sum(common.values())==sum(x['n'] for x in stats['matched']),
            'cell population')
    main=dict(params,**flat(stats),**layer)
    lost=[dict(params,ticker=p,t=t,side=i,total=raw[p,t,i],common=common[p,t,i],
          excluded=raw[p,t,i]-common[p,t,i]) for p,t,i in sorted(raw)]
    excluded=[dict(params,excluded=k,**flat(matched(label,v))) for k,v in folds(rows,part)]
    return main,lost,excluded


def reduce(panel,kept,signals,traces):
    books={}
    for name,v in kept.items():
        orders={(r.known.date(),r.ticker,r.kind):r for r in v['requests'].itertuples(index=False)}
        require(len(orders)==len(v['requests']),'duplicate audit keys')
        books[name]=orders,traces[name],v.get('context',v.get('opportunity'))
    require(approved(books)==signals,'changed evidence')
    for a,b in MONEY+WIDE:
        compare(traces[a].proof,traces[b].proof)
    main,attrition,exclusions,funnel=[],[],[],[]
    for pre in ('','E_'):
        orders=books[pre+'M'][0]
        trades={(v.ticker,v.vhod):v for v in kept[pre+'M']['trades'].itertuples()}
        for (reg,label),rows in sample(books,signals,pre).items():
            item,lost,ex=summary_rows(rows,reg,label,pre,orders,trades,signals)
            main.append(item)
            attrition.extend(lost)
            exclusions.extend(ex)
        for reg in (1,2):
            for state in ('X','Y',''):
                q=[v for (d,p,k),v in orders.items() if k=='AGAIN' and 1+(d.year>=2019)==reg
                   and v.state==state]
                active=[v for v in q if pd.notna(v.entry)]
                funnel.append((pre+'M','R'+str(reg),state or '-',len(q),sum(v.accepted for v in q),
                        len(active),len({v.known.date() for v in active}),len({v.ticker for v in active}),
                        sum('INCOMPLETE' in v.obstacles for v in q),sum('OCCUPIED' in v.obstacles for v in q),
                        sum('NO_STATE' in v.obstacles for v in q),
                        sum('BAN' in v.obstacles for v in q),sum(bool(v.obstacles) for v in q)))
    require(len(main)==88 and sum(q['required'] for q in main)==40 and len(exclusions)==1804,
            'conditioning table size')
    key=list(main[0])[:6]
    return dict(support=pd.DataFrame(main),exclusions=pd.DataFrame(exclusions),
                attrition=pd.DataFrame(attrition,columns=key+'ticker t side total common excluded'.split()),
                shapes=profiles(signals,books),
                states=states(kept),
                funnel=pd.DataFrame(funnel,columns=('book part state n accepted filled dates tickers '
                                    'incomplete occupied unavailable ban rejected').split()))


def states(kept):
    records=[]
    for name,rows in kept.items():
        if name=='E_REF':
            continue
        q=rows['requests']
        tr={(v.ticker,v.vhod):v for v in rows['trades'].itertuples()}
        for y in (1,2):
            for s in ('X','Y'):
                eligible=q.loc[(q.kind=='AGAIN')&(q.state==s)&q.entry.notna()&
                               ((q.known.dt.year<2019)==(y==1))]
                grouped=[tr[r.ticker,r.entry] for r in eligible.itertuples()]
                n=len(grouped)
                dates=eligible.known.dt.normalize().nunique()
                stocks=eligible.ticker.nunique()
                fee=fsum(x.ves*.0005*(1+int(pd.notna(x.vyhod))) for x in grouped)
                net=fsum(x.rezultat for x in grouped)
                nominal=fsum(x.ves for x in grouped)
                records.append((name,'R'+str(y),s,n,dates,stocks,dates>=20 and stocks>=5,
                    net/17,fee/17,(net+fee)/17,10000*net/nominal if n else None,
                    10000*fee/nominal if n else None))
    return pd.DataFrame(records,columns='book part state n dates stocks supported net fee gross unit hurdle'.split())
