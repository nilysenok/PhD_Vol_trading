"""Recompute the signed statement from the two sets of aggregate tables only."""
import math
from fractions import Fraction
import numpy as np
import pandas as pd
from candidate.numbers import near,require
from s503.schema import NAMES
from study03.relationships import PAIRS
from study.summary import TARGET,PART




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
    require(N is None or type(N)==int and N>0,'N bound')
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
            require(row.holm==holm/count and (pd.isna(row.attempts) and pd.isna(row.guard) if N is None
                    else row.attempts==N and row.guard==min(1.,N*n/count)),'search identity')
            records.append(dict(book=p,masks=count,observed=row.observed,n=n,nmax=z,
                    raw=n/count,maxT=z/count,holm=holm/count,N=N,
                    search=min(1.,N*n/count) if N else None,binary=math.ceil(math.log2(N*20)) if N else None))
    return pd.DataFrame(records)



def verify_effects(frame):
    for q in frame.itertuples():
        missing = q.weight==0
        enough = min(q.yes_matched_dates,q.no_matched_dates)>=20 and min(q.yes_matched_tickers,q.no_matched_tickers)>=5
        require(q.status==('SUPPORTED' if enough else 'INSUFFICIENT'),'screen')
        require(missing==(q.common==0) and all(pd.isna(k)==missing for k in
                (q.num,q.den,q.contrast,q.sign)),'unavailable estimate')
        for side in ('yes','no'):
            n=getattr(q,side+'_raw_n')
            left=getattr(q,side+'_matched_n')
            loss=getattr(q,side+'_loss')
            require(0<=left<=n and (pd.isna(loss) if n==0 else loss==1-left/n),'loss denominator')
        if not missing:
            value=Fraction(int(q.num),int(q.den))
            require(str(value.numerator)==q.num and str(value.denominator)==q.den and
                    (value>0)-(value<0)==q.sign and float(value)==q.contrast,'exact sign')


def stage(tables):
    money=tables['differences'].set_index(['a','b','part'])
    cover=tables['support'].set_index(['book','part'])
    scores=tables['scores'].set_index('book')
    out=[]
    def sign(v):
        return None if pd.isna(v.sign) else int(v.sign)
    def good(v):
        return bool(v.net>0 and v['xs']>0 and v.k>=0 and v.clean>0)
    for prefix in ('','E_'):
        for idea,control in PAIRS.items():
            a,b=prefix+idea,prefix+control
            for r in PART[1:]:
                v=money.loc[a,b,r]
                s=cover.loc[a,r]
                j=cover.loc[a+'_visits',r]
                rec=None
                rec_sign=None
                if idea=='C':
                    groups=[cover.loc[prefix+k,r] for k in ('CP','CP_direct','CP_reverse')]
                    rec=all(q.status=='SUPPORTED' for q in groups)
                    if all(sign(q) is not None for q in groups):
                        rec_sign=all(sign(q)>0 for q in groups)
                flags=[scores.at[a,'gate_'+q] for q in ('sh','positive','w5','dd','measure')]
                base=None if any(pd.isna(x) for x in flags) else sum(map(int,flags))
                out.append(dict(book=a,control=b,part=r,coverage=s.status,sign=sign(s),
                    visits=j.status,visits_sign=sign(j),record_coverage=rec,record_positive=rec_sign,
                    net=v.net,x=v['xs'],k=v.k,clean=v.clean,money=good(v),
                    pooled=good(money.loc[a,a+'P',r]),simple=good(money.loc[a,prefix+'Q',r]),
                    evening=good(money.loc[a,'E_REF',r]) if prefix else None,
                    reference=base,target=sum(int(scores.at[a,'target_'+q]) for q in TARGET)))
    return pd.DataFrame(out)


def differences(tables):
    frame = tables['scores'].set_index('book')
    return pd.DataFrame([dict(book=k,**{f:float(row[f])-base for f,base in TARGET.items()})
                         for k,row in frame.iterrows()])


def review(tables,N):
    reconcile(tables)
    omissions=tables['exclusions']
    support=tables['support']
    require(len(support)==60 and len(omissions)==1230 and
            not support.duplicated(['book','part']).any() and
            not omissions.duplicated(['book','part','excluded']).any(),'leave-one-out')
    for q in support.itertuples():
        z=omissions.loc[(omissions.book==q.book)&(omissions.part==q.part)]
        from r05_adapter import PAPERS
        years=range(2015,2019) if q.part=='R1' else range(2019,2022)
        require(set(z.excluded)==set(PAPERS)|set(map(str,years)),'omission set')
        expected=21 if q.part=='R1' else 20
        require(len(z)==expected and
                z[['net','x']].isna().eq(q.book.endswith(('_visits','_direct','_reverse'))).all().all(),'omission coverage')
    verify_effects(omissions)
    verify_effects(support)
    return dict(search=adjustment(tables,N),stage=stage(tables),margins=differences(tables))
