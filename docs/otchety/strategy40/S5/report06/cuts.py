"""Recompute the signed statement from the two sets of aggregate tables only."""
import math
import pandas as pd
from candidate.numbers import near,require
from s506.schema import NAMES
from study06.relationships import PAIRS
from s506.coverage import CONTROLS, LABELS, MONEY, MANDATORY,WIDE
from study06.flow import DENOM
from study06.signs import signature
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
        pre='E_' if q.combined else ''
        require(q.sides==2 and q.label in LABELS and q.required==(q.label in MANDATORY) and
                q.book==pre+q.label and q.control==pre+DENOM[q.label],'control label')
        empty=q.weight==0
        require(0<=q.common<=q.cells and (q.common==0)==empty,'mass')
        enough=True
        for g in (0,1):
            def counts(tag):
                a,d,t=(getattr(q,tag+str(g)+'_'+k) for k in ('n','dates','tickers'))
                require(0<=min(d,t) and max(d,t)<=a<=d*t and t<=17,'sample counts')
                return a,d,t
            before=counts('raw')
            after=counts('matched')
            require(all(x>=y for x,y in zip(before,after)) and
                    q.common<=q.weight<=after[0] and (after[0]==0)==empty,'common cells')
            enough &= after[1]>=20 and after[2]>=5
        require(q.status==('SUPPORTED' if enough else 'INSUFFICIENT'),'screen')
        signature(q)


REQUIRED={x:tuple(k for k in MANDATORY if k[0]==x) for x in PAIRS}


def status(rows):
    enough=[q for q in rows if q.status=='SUPPORTED']
    if any(q.sign<=0 for q in enough):
        return 'REJECT'
    if len(enough)!=len(rows):
        return 'INSUFFICIENT'
    if not all(q.agreement for q in enough):
        return 'UNSTABLE'
    return 'POSITIVE'


def good(v):
    return bool(v.net>0 and v['xs']>0 and v.k>=0 and v.clean>0)


def stage(tables):
    money=tables['differences'].set_index(['a','b','part'])
    cover=tables['support'].set_index(['book','part'])
    scores=tables['scores'].set_index('book')
    clock=tables['clock'].set_index(['book','part'])
    require(money.index.is_unique and all((a,b,p) in money.index for a,b in MONEY+WIDE for p in PART),
            'money pairs')
    out=[]
    for prefix in ('','E_'):
        for idea,control in PAIRS.items():
            a,b=prefix+idea,prefix+control
            for r in PART[1:]:
                v=money.loc[a,b,r]
                needed=[cover.loc[prefix+x,r] for x in REQUIRED[idea]]
                controls=[prefix+x for x in CONTROLS[idea]]
                if prefix:
                    controls.append('E_REF')
                absent=[k for k in [a,*controls] if not clock.at[(k,r),'n']]
                failed=[c for c in controls if not good(money.loc[a,c,r])]
                flags=[scores.at[a,'gate_'+q] for q in ('sh','positive','w5','dd','measure')]
                base=None if any(pd.isna(x) for x in flags) else sum(map(int,flags))
                out.append(dict(book=a,control=b,part=r,required=status(needed),
                    eligible=len(needed),sufficient=sum(q.status=='SUPPORTED' for q in needed),
                    underpowered=','.join(x for x,q in zip(REQUIRED[idea],needed) if q.status!='SUPPORTED'),
                    unstable=','.join(x for x,q in zip(REQUIRED[idea],needed) if q.weight and not q.agreement),
                    net=v.net,x=v['xs'],k=v.k,clean=v.clean,gross=v.gross,
                    money=not failed,failed=','.join(failed),no_fills=','.join(absent),
                    primary=good(v),evening=good(money.loc[a,'E_REF',r]) if prefix else None,
                    day=clock.at[(idea,r),'net']>0 and clock.at[(idea,r),'x']>0,
                    day_fills=int(clock.at[(idea,r),'n']),
                    reference=base,target=sum(int(scores.at[a,'target_'+q]) for q in TARGET)))
    return pd.DataFrame(out)


def reserve_counts(c,ledger,reserves):
    require(len(c)==2 and ledger.n.sum()==reserves.n.sum() and
            ledger.accepted.sum()==reserves.accepted.sum() and
            ledger.loc[ledger.sale!='NOT_FILLED','n'].sum()==reserves.wanted.sum()==c.n.sum() and
            (reserves.strict+reserves.denied==reserves.wanted).all() and
            (reserves.wanted<=reserves.accepted).all() and
            (reserves.denied<=reserves.reserve_denied).all() and
            (reserves.reserve_denied<=reserves.accepted).all(),'two cash ledgers')


def paths(tables):
    path=tables['path']
    timing=tables['timing']
    parts=tables['components']
    cash=tables['reserve']
    delay=tables['delay']
    for name in NAMES[1:]:
        c=tables['clock'].loc[tables['clock'].book==name]
        reserve_counts(c,delay[delay.book==name],cash[cash.book==name])
        for q in c.itertuples():
            rows=parts[(parts.book==name)&(parts.part==q.part)]
            require(q.n==rows.n.sum(),'campaign population')
            near(math.fsum(rows.net),q.entry_net)
            near(math.fsum(rows.k),q.k)
            near(math.fsum(rows.removed),q.entry_out)
            day=rows[rows.kind=='DAY']
            tape=path[(path.book==name)&(path.part==q.part)]
            times=timing[(timing.book==name)&(timing.part==q.part)]
            require(tape.n.sum()==day.n.sum()==times.n.sum(),'day count')
            near(math.fsum(day.net),math.fsum(tape.net_sum)/17)
            for x in tape.itertuples():
                require(x.holding_n==(0 if x.sale=='RIGHT_EDGE' else x.n) and
                        x.before_n==x.net_n==x.n,'uncensored coverage')
                near(x.before_sum,math.fsum(getattr(x,k+'_sum') for k in
                    ('gap','pre_open','first','hour','wait_break','confirm','queue')))
            for v in times.itertuples():
                require((not v.at_start or v.same_o and v.opening_minutes_sum==0) and
                        (not v.at_core or v.same_p and v.prev_minutes_sum==0) and
                        v.wait_minutes_sum==10*v.n,'clock labels')
    moves=tables['moves']
    require(len(tables['differences'])==186,'all pairs')
    for q in tables['differences'].itertuples():
        if q.part!='R':
            continue
        v=moves[(moves.a==q.a)&(moves.b==q.b)]
        near(math.fsum(v.net),q.net)
        for pct in (1,5,10):
            delta=[]
            for side,name in zip('ab',(q.a,q.b)):
                tail=tables['tail']
                row,=tail[(tail.book==name)&(tail.top==pct)].itertuples()
                require(row.n==v[f'out_{side}_{pct}'].sum(),'percentile n')
                delta.append(row.removed)
            near(delta[0]-delta[1],math.fsum(v[f'out_common_{pct}'])+math.fsum(v[f'out_unique_{pct}']))


def review(tables,N=None):
    from r05_adapter import PAPERS
    reconcile(tables)
    omissions=tables['exclusions']
    support=tables['support']
    require(len(support)==80 and len(omissions)==1640 and
            set(support.book)=={p+k for p in ('','E_') for k in LABELS} and
            not support.duplicated(['book','part']).any() and support.required.sum()==44 and
            not omissions.duplicated(['book','part','excluded']).any(),'leave-one-out')
    cuts=tables['attrition']
    shapes=tables['shapes']
    require(len(shapes)==320 and not shapes.duplicated(['book','part','side','weighted']).any(),
            'exposure groups')
    for q in support.itertuples():
        z=omissions.loc[(omissions.book==q.book)&(omissions.part==q.part)]
        years=range(2015,2019) if q.part=='R1' else range(2019,2022)
        require(set(z.excluded)==set(PAPERS)|set(map(str,years)),'omission coverage')
        for side in range(q.sides):
            subset=cuts[(cuts.book==q.book)&(cuts.part==q.part)&(cuts.side==side)]
            n=getattr(q,f'raw{side}_n')
            kept=getattr(q,f'matched{side}_n')
            require(subset.total.sum()==n and subset.common.sum()==kept and
                    subset.excluded.sum()==n-kept,'coverage chain')
            by=shapes[(shapes.book==q.book)&(shapes.part==q.part)&(shapes.side==side)]
            for v in by.itertuples():
                require(v.n==(kept if v.weighted else n) and pd.isna(v.net)==(not v.n),'shape size')
                near(v.mass,q.weight if v.weighted else n)
    verify_effects(omissions)
    verify_effects(support)
    paths(tables)
    return dict(adjustment=adjustment(tables,N),stage=stage(tables))
