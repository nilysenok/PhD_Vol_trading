"""Recompute the signed statement from the two sets of aggregate tables only."""
import math
from fractions import Fraction
import numpy as np
import pandas as pd
from candidate.numbers import near,require
from candidate.storage import NAMES
from candidate.features import PAIRS
from study.summary import TARGET,PART

SIZE = 10**12


def reconcile(tables):
    scores = tables['scores'].set_index('book')
    require(list(scores.index)==list(NAMES),'book order')
    slices = tables['slices']
    time = tables['clock'].set_index(['book','part'])
    for book,row in scores.iterrows():
        for key,floor in TARGET.items():
            require(row['target_'+key]==int(row[key]>=floor),'gate '+key)
        all_slices = slices.loc[slices.book==book]
        whole, = all_slices.loc[all_slices.group=='total'].itertuples()
        require(whole.dates*17==whole.observations and whole.buy==row.trades,'calendar')
        for field in ('net','gn','gi','b','dv','u','fee','rf','xs','forced','open_day'):
            for group,p in all_slices.groupby('group'):
                near(math.fsum(p[field]),getattr(whole,field))
        clock = time.loc[book]
        near(math.fsum(clock.k),math.fsum(clock.reduced))
        near(math.fsum(clock.net),whole.net)
        near(math.fsum(clock.x),whole.xs)
        require(int(clock.removed.sum())==int(row.removed),'W5')
    for o in tables['differences'].itertuples():
        def val(book,field):
            return time.at[(book,o.part),field] if o.part!='R' else math.fsum(time.loc[book,field])
        for k in ('net','x','k','clean','fee','reduced'):
            near(getattr(o,'xs' if k=='x' else k),val(o.a,k)-val(o.b,k))


def adjustment(tables,N):
    require(type(N)==int and N>0,'N bound')
    masks = tables['maxT'].set_index(['book','masks'])
    require(len(masks)==6,'family')
    records = []
    for count in (128,16):
        steps = sorted((masks.at[(p,count),'n'],p) for p in PAIRS)
        holm = 0
        for j,(n,p) in enumerate(steps):
            row = masks.loc[p,count]
            z = int(row.nmax)
            require(1<=n<=z<=count,'signed masks')
            holm = min(count,max(holm,(3-j)*n))
            records.append(dict(book=p,masks=count,observed=row.observed,n=n,nmax=z,
                    raw=n/count,maxT=z/count,holm=holm/count,N=N,
                    search=min(1.,N*n/count),binary=math.ceil(math.log2(N*20))))
    return pd.DataFrame(records)


def stage(tables):
    money = tables['differences'].set_index(['a','b','part'])
    support = tables['support'].set_index(['book','part'])
    scores = tables['scores'].set_index('book')
    decisions = []
    for prefix in ('','E_'):
        for idea,control in PAIRS.items():
            a,b = prefix+idea,prefix+control
            for r in PART[1:]:
                v = money.loc[a,b,r]
                s = support.loc[a,r]
                ok = bool(s.status=='SUPPORTED')
                replacement = not prefix or s.replacement=='SUPPORTED'
                positive = bool(pd.notna(s.contrast) and s.contrast>0)
                stage = bool(v.net>0 and v['xs']>0 and v.k>=0 and v.clean>0)
                decisions.append(dict(book=a,control=b,part=r,coverage=int(ok),rotation=int(replacement),
                    contrast=int(positive),net=v.net,x=v['xs'],k=v.k,clean=v.clean,money=int(stage),
                    reference=sum(int(scores.at[a,'gate_'+q]) for q in ('sh','positive','w5','dd','measure')),
                    target=sum(int(scores.at[a,'target_'+q]) for q in TARGET)))
    return pd.DataFrame(decisions)


def differences(tables):
    frame = tables['scores'].set_index('book')
    return pd.DataFrame([dict(book=k,**{f:float(row[f])-base for f,base in TARGET.items()})
                         for k,row in frame.iterrows()])


def review(tables,N):
    reconcile(tables)
    return dict(search=adjustment(tables,N),stage=stage(tables),margins=differences(tables))
