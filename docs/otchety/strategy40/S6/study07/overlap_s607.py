"""300 pairs of saved S6-07 policies, including common dates and real risk overlap."""
from itertools import combinations
from math import fsum
import numpy as np
import pandas as pd
from envelope import require
from coverage_s607 import PAIRS,EXTRA
from source_s607 import NAMES

FIELDS = 'gn gi b dv fee net xs'.split()
KEYS = dict(D='i t d',H='i t d h',R='t d',J='i t',T='i t entry',U='i t entry',S='i p',
            C='i period',L='i j d',P='i j part field',V='a b p kind')


def simultaneous(trades,days):
    """Sweep half-open risk intervals. The old check uses twelve fixed IDs."""
    from revision_market_check_pairs import merged
    from collections import defaultdict
    events=defaultdict(list)
    for i,book in trades.groupby("i"):
        for a,b in merged(book):
            require(a<b and 0<=i<len(NAMES),"risk interval")
            events[a].append((1,i))
            events[b].append((0,i))
    dates=pd.DatetimeIndex(days)
    held=set()
    seen=set()
    previous=None
    for point in sorted(events):
        if len(held)>1:
            lo=dates.searchsorted(previous.normalize())
            hi=dates.searchsorted(point.ceil("D"))
            seen.update((i,j,day,1) for i,j in combinations(sorted(held),2) for day in days[lo:hi])
        for buy,i in sorted(events[point]):
            if buy:
                require(i not in held,"unmerged interval")
                held.add(i)
            else:
                held.remove(i)
        previous=point
    require(not held,"open risk interval")
    return sorted(seen)


def pair_table(role,D,T):
    if role=='author':
        from revision_market_author import merge_intervals,overlap,pair_stat
        by,active,held = {},{},{}
        for i,book in D.groupby('i'):
            days = book.sort_values(['d','t']).groupby('d')
            by[i] = days[FIELDS].agg(fsum)/17.
            active[i] = days.exp.max().to_numpy()>0
            held[i] = merge_intervals(T[T.i==i])
        dates = by[0].index
        period = dict(R=dates>='',R1=dates<'2019',R2=dates>='2019')
        L,P = [],[]
        for i,j in combinations(range(len(NAMES)),2):
            risk = overlap(held[i],held[j]).intersection(dates)
            L.extend((i,j,d,1) for d in sorted(risk))
            extra = dict(common=active[i]&active[j],overlap=dates.isin(risk))
            for part,mask in period.items():
                for field in FIELDS+list(extra):
                    key = field if field in FIELDS else 'net'
                    selected = mask if field in FIELDS else mask&extra[field]
                    args = [by[k][key].to_numpy()[selected] for k in (i,j)]
                    P.append((i,j,part,field,*pair_stat(*args)))
    else:
        from revision_market_check_pairs import stats
        dates = sorted(D.d.unique())
        L = simultaneous(T,dates)
        portfolios = {}
        for (i,d),f in D.groupby(['i','d']):
            portfolios[i,d] = {k:fsum(f[k])/17 for k in FIELDS}
            portfolios[i,d]['active'] = any(f.exp>0)
        P = []
        for i,j in combinations(range(len(NAMES)),2):
            joint = {d for a,b,d,_ in L if a==i and b==j}
            for part in ('R','R1','R2'):
                for field in FIELDS+['common','overlap']:
                    x,y = [],[]
                    for d in dates:
                        if part!='R' and (part=='R1')!=(int(d[:4])<=2018):
                            continue
                        l,r = portfolios[i,d],portfolios[j,d]
                        if field=='common' and not (l['active'] and r['active']):
                            continue
                        if field=='overlap' and d not in joint:
                            continue
                        key = field if field in FIELDS else 'net'
                        x.append(l[key])
                        y.append(r[key])
                    P.append((i,j,part,field,*stats(x,y)))
    require(len(P)==300*3*9,'pair coverage')
    return pd.DataFrame(L,columns='i j d overlap'.split()),pd.DataFrame(P,columns='i j part field n cov corr loss'.split())


def contrast(role,T,U):
    kinds = ['same','exit','entry','only_a','only_b']
    data = T.merge(U,on=['i','t','entry'],validate='one_to_one')
    data['day'] = data.entry.str[:10] if len(data) else ''
    require(len(data)==len(T) and not data.duplicated(['i','t','day']).any(),'purchase IDs')
    totals = []
    for l_name,r_name in PAIRS+EXTRA:
        a,b=NAMES.index(l_name),NAMES.index(r_name)
        if role=='author':
            sides = [{(r.t,r.day):r for r in data.loc[data.i==k].itertuples()} for k in (a,b)]
            cells = {key:[] for key in kinds}
            for key in sorted(set(sides[0])|set(sides[1])):
                l,r = (v.get(key) for v in sides)
                label = 'only_b' if l is None else 'only_a' if r is None else 'entry' if l.entry!=r.entry else (
                    'same' if l.exit==r.exit or pd.isna(l.exit) and pd.isna(r.exit) else 'exit')
                if label=='same':
                    require(abs(l.net-r.net)<=2.e-12,'common trades')
                cells[label].append((l,r))
            for p in (1,5,10):
                for label,group in cells.items():
                    flags = [(bool(x and getattr(x,'top'+str(p))),bool(y and getattr(y,'top'+str(p))))
                             for x,y in group]
                    raw = [fsum(v[s].net for v in group if v[s]) for s in range(2)]
                    net = [fsum(v[s].net for v,f in zip(group,flags) if v[s] and not f[s]) for s in range(2)]
                    totals.append([a,b,p,label,len(group),*raw,*net,flags.count((True,False)),
                                   flags.count((False,True)),flags.count((True,True))])
        else:
            f = data[data.i==a].merge(data[data.i==b],on=['t','day'],how='outer',suffixes=['_a','_b'])
            same = (f.exit_a==f.exit_b)|(f.exit_a.isna()&f.exit_b.isna())
            f['kind'] = np.select([f.i_a.isna(),f.i_b.isna(),f.entry_a!=f.entry_b,~same],
                                   ['only_b','only_a','entry','exit'],default='same')
            require((abs(f.loc[f.kind=='same','net_a']-f.loc[f.kind=='same','net_b'])<=2e-12).all(),
                    'matched amount')
            for label in kinds:
                z = f[f.kind==label]
                for p in (1,5,10):
                    left,right = [z['top'+str(p)+'_'+s].eq(1) for s in 'ab']
                    totals.append([a,b,p,label,len(z),fsum(z.net_a.dropna()),fsum(z.net_b.dropna()),
                                   fsum(z.net_a[~left].dropna()),fsum(z.net_b[~right].dropna()),
                                   int((left&~right).sum()),int((right&~left).sum()),int((left&right).sum())])
    return pd.DataFrame(totals,columns='a b p kind n net_a net_b k_a k_b out_a out_b both'.split())


def attach(role,values,ends):
    values['L'],values['P'] = pair_table(role,values["D"],observed(values["T"],ends))
    values["O"]=named(role,values["D"],observed(values["T"],ends),values["L"])
    values['V'] = contrast(role,values['T'],values['U'])
    require(not values["V"].loc[values["V"].kind=="exit","n"].sum(),"unchanged terms")
    for (a,b,p),f in values['V'].groupby(['a','b','p']):
        for k,r in zip((a,b),'ab'):
            s = values['S'].loc[(values['S'].i==k)&(values['S'].p==p)].iloc[0]
            require(abs(fsum(f['net_'+r])-s.top-s.k)<=2e-12 and abs(fsum(f['k_'+r])-s.k)<=2e-12
                    and f['out_'+r].sum()+f.both.sum()==s.removed,'concentration identity')
    return values


def observed(trades,ends):
    # The end of actual observation may precede the global horizon.
    bounded=trades.copy()
    for r in trades.loc[trades.exit.isna()].itertuples():
        cutoff=ends[(NAMES[r.i],r.t,pd.Timestamp(r.entry))]
        require(cutoff>pd.Timestamp(r.entry),"mark clock")
        bounded.at[r.Index,"exit"]=cutoff.isoformat()
    return bounded


def named(role,d,t,l):
    """Match actual time at risk within a single ticker before any aggregation."""
    from revision_market_author import merge_intervals,overlap
    from collections import defaultdict
    days=sorted(d.d.unique())
    known=set(days)
    risk={(i,j):set(g.d) for (i,j),g in l.groupby(["i","j"])}
    entries=defaultdict(list)
    for symbol,money in d.groupby("t"):
        local=t[t.t==symbol]
        if role=="author":
            clocks={i:merge_intervals(q) for i,q in local.groupby("i")}
            signals=((i,j,day,1) for i,j in combinations(sorted(clocks),2)
                     for day in sorted(overlap(clocks[i],clocks[j])&known))
        else:
            signals=simultaneous(local,days)
        prices={(x.i,x.d):x.net for x in money.itertuples()}
        for i,j,date,_ in signals:
            require(date in risk[i,j],"same ticker outside concurrent portfolio exposure")
            entries[i,j].append((date,symbol,prices[i,date],prices[j,date]))
    rows=[]
    for i,j in combinations(range(len(NAMES)),2):
        for part in ("R","R1","R2"):
            kept=[x for x in entries[i,j] if part=="R" or (x[0]<"2019")== (part=="R1")]
            losses=[x for x in kept if x[2]<0 and x[3]<0]
            rows.append(dict(i=i,j=j,part=part,keys=len(kept),dates=len({x[0] for x in kept}),
                             tickers=len({x[1] for x in kept}),losses=len(losses),
                             loss_dates=len({x[0] for x in losses}),
                             loss_i=fsum(x[2] for x in losses)/17,loss_j=fsum(x[3] for x in losses)/17))
    require(len(rows)==900,"same-name risk")
    return pd.DataFrame(rows)
