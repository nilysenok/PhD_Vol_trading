"""Recompute the signed statement from the two sets of aggregate tables only."""
import math
from fractions import Fraction
import numpy as np
import pandas as pd
from candidate.numbers import near,require
from s504.schema import NAMES
from study04.relationships import PAIRS
from s504.coverage import CONTROLS, LABELS, MONEY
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


        observed=(q.fresh_num,q.fresh_den,q.exact_num,q.exact_den,q.fresh_sign,q.exact_sign,
                  q.agreement,q.prefix_no,q.prefix_yes,q.within_no,q.within_yes)
        require(all(pd.isna(v)==missing for v in observed),'diagnostic missingness')
        if not missing:
            fresh=Fraction(int(q.fresh_num),int(q.fresh_den))
            exact=Fraction(int(q.exact_num),int(q.exact_den))
            require(value-fresh==Fraction(q.prefix_yes)-Fraction(q.prefix_no)
                    and fresh-exact==Fraction(q.within_yes)-Fraction(q.within_no),'signed components')
            require((fresh>0)-(fresh<0)==q.fresh_sign and (exact>0)-(exact<0)==q.exact_sign and
                    q.agreement==(q.sign==q.exact_sign==q.fresh_sign),'sign classification')


REQUIRED={'A':('A',),'B':('B','B_N','B_acc'),'C':('C','C_L','C_H')}


def status(rows):
    enough=[q for q in rows if q.status=='SUPPORTED']
    if any(q.sign<=0 for q in enough):
        return 'REJECT'
    if len(enough)!=len(rows):
        return 'INSUFFICIENT'
    if not all(q.agreement for q in enough):
        return 'UNSTABLE'
    return 'POSITIVE'


def stage(tables):
    money=tables['differences'].set_index(['a','b','part'])
    cover=tables['support'].set_index(['book','part'])
    scores=tables['scores'].set_index('book')
    clock=tables['clock'].set_index(['book','part'])
    require(money.index.is_unique and all((a,b,p) in money.index for a,b in MONEY for p in PART),
            'money pairs')
    out=[]
    def good(v):
        return bool(v.net>0 and v['xs']>0 and v.k>=0 and v.clean>0)
    for prefix in ('','E_'):
        for idea,control in PAIRS.items():
            a,b=prefix+idea,prefix+control
            for r in PART[1:]:
                v=money.loc[a,b,r]
                s=cover.loc[a,r]
                needed=[cover.loc[prefix+x,r] for x in REQUIRED[idea]]
                controls=[prefix+x for x in CONTROLS[idea]]
                if prefix:
                    controls.append('E_REF')
                failed=[c for c in controls if not good(money.loc[a,c,r])]
                flags=[scores.at[a,'gate_'+q] for q in ('sh','positive','w5','dd','measure')]
                base=None if any(pd.isna(x) for x in flags) else sum(map(int,flags))
                out.append(dict(book=a,control=b,part=r,coverage=s.status,sign=s.sign,
                    exact=s.exact_sign,fresh=s.fresh_sign,agreement=s.agreement,
                    required=status(needed),eligible=len(needed),
                    sufficient=sum(q.status=='SUPPORTED' for q in needed),
                    net=v.net,x=v['xs'],k=v.k,clean=v.clean,
                    money=not failed,failed=','.join(failed),
                    gross=v.gross,primary=good(v),
                    evening=good(money.loc[a,'E_REF',r]) if prefix else None,
                    day=clock.at[(idea,r),'net']>0 and clock.at[(idea,r),'x']>0,
                    reference=base,target=sum(int(scores.at[a,'target_'+q]) for q in TARGET)))
    return pd.DataFrame(out)


def differences(tables):
    frame=tables['scores'].set_index('book')
    return pd.DataFrame([dict(book=k,**{f:float(row[f])-base for f,base in TARGET.items()})
                         for k,row in frame.iterrows()])


def review(tables,N):
    from r05_adapter import PAPERS
    reconcile(tables)
    omissions=tables['exclusions']
    support=tables['support']
    require(len(support)==100 and len(omissions)==2050 and
            set(support.book)=={p+k for p in ('','E_') for k in LABELS} and
            not support.duplicated(['book','part']).any() and
            not omissions.duplicated(['book','part','excluded']).any(),'leave-one-out')
    flow=tables['funnel']
    cuts=tables['attrition']
    for q in support.itertuples():
        z=omissions.loc[(omissions.book==q.book)&(omissions.part==q.part)]
        years=range(2015,2019) if q.part=='R1' else range(2019,2022)
        require(set(z.excluded)==set(PAPERS)|set(map(str,years)) and
                z[['net','xs']].notna().all().all(),'omission coverage')
        group=flow[(flow.book==q.book)&(flow.part==q.part)]
        for side,tag,label in ((1,'yes','ACCEPT'),(0,'no','EXCLUDE')):
            subset=cuts[(cuts.book==q.book)&(cuts.part==q.part)&(cuts.side==side)]
            n=getattr(q,tag+'_raw_n')
            kept=getattr(q,tag+'_matched_n')
            require(group.loc[group.reason==label,'n'].sum()==n==subset.n.sum() and
                    subset.common.sum()==kept and subset.lost.sum()==n-kept,'coverage chain')
    verify_effects(omissions)
    verify_effects(support)
    return dict(search=adjustment(tables,N),stage=stage(tables),margins=differences(tables))
