"""Recompute the signed statement from the two sets of aggregate tables only."""
import math
import json
from fractions import Fraction
import numpy as np
import pandas as pd
from candidate.numbers import near,require
from s505.schema import NAMES
from study05.relationships import PAIRS
from s505.coverage import CONTROLS, LABELS, MONEY, FOUR,MANDATORY,WIDE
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
        n=q.sides
        require(n==(4 if q.label in FOUR else 2) and q.required==(q.label in MANDATORY),'arms')
        fields=(q.means,q.contrasts,q.prefix,q.within,q.contrast,q.sign,q.fresh,q.exact,q.agreement)
        missing=q.weight==0
        require((q.common==0)==missing and all(pd.isna(k)==missing for k in fields),'missingness')
        enough=True
        for g in range(n):
            def counts(tag):
                a,d,t=(getattr(q,tag+str(g)+'_'+k) for k in ('n','dates','tickers'))
                require(max(d,t)<=a<=d*t and t<=17,'sample counts')
                return a,d,t
            before=counts('raw')
            after=counts('matched')
            require(all(x>=y for x,y in zip(before,after)) and
                    q.common<=q.weight<=after[0] and (after[0]==0)==missing,'common cells')
            enough &= after[1]>=20 and after[2]>=5
        require(q.status==('SUPPORTED' if enough else 'INSUFFICIENT'),'screen')
        if missing:
            continue
        means=[tuple(map(Fraction,v)) for v in json.loads(q.means)]
        require(len(means)==n and all(len(v)==3 for v in means),'dimensions')
        require([str(a-b) for a,b,c in means]==json.loads(q.prefix) and
                [str(b-c) for a,b,c in means]==json.loads(q.within),'signed components')
        diffs=[]
        for axis in zip(*means):
            if n==2:
                diffs.append([axis[1]-axis[0]])
            else:
                i,d,j,both=axis
                diffs.append([both-d,both-j,both-i,(both-j)-(d-i)])
        proof=[]
        for values in zip(*diffs):
            signs=[(x>0)-(x<0) for x in values]
            proof.append(dict(signs=signs,agreement=len(set(signs))==1,
                    ratios=[[str(x.numerator),str(x.denominator)] for x in values]))
        require(json.loads(q.contrasts)==proof and [q.sign,q.fresh,q.exact]==proof[0]['signs'] and
                float(diffs[0][0])==q.contrast and q.agreement==all(v['agreement'] for v in proof),
                'sign classification')


REQUIRED={'A':('A','A_O'),'B':('B','B_O'),'C':MANDATORY[4:]}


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
    states=tables['states'].set_index(['book','part','state'])
    def good(v):
        return bool(v.net>0 and v['xs']>0 and v.k>=0 and v.clean>0)
    for prefix in ('','E_'):
        for idea,control in PAIRS.items():
            a,b=prefix+idea,prefix+control
            for r in PART[1:]:
                v=money.loc[a,b,r]
                s=cover.loc[prefix+REQUIRED[idea][0],r]
                specific={'A':'X','B':'Y','C':'XY'}[idea]
                cl=[states.loc[a,r,x] for x in specific]
                earned='REJECT' if any(q.supported and q.net<=0 for q in cl) else (
                       'POSITIVE' if all(q.supported for q in cl) else 'INSUFFICIENT')
                needed=[cover.loc[prefix+x,r] for x in REQUIRED[idea]]
                controls=[prefix+x for x in CONTROLS[idea]]
                if prefix:
                    controls.append('E_REF')
                failed=[c for c in controls if not good(money.loc[a,c,r])]
                flags=[scores.at[a,'gate_'+q] for q in ('sh','positive','w5','dd','measure')]
                base=None if any(pd.isna(x) for x in flags) else sum(map(int,flags))
                out.append(dict(book=a,control=b,part=r,coverage=s.status,sign=s.sign,
                    exact=s.exact,fresh=s.fresh,retry=earned,agreement=s.agreement,
                    required=status(needed),eligible=len(needed),
                    sufficient=sum(q.status=='SUPPORTED' for q in needed),
                    net=v.net,x=v['xs'],k=v.k,clean=v.clean,
                    underpowered=','.join(x for x,q in zip(REQUIRED[idea],needed) if q.status!='SUPPORTED'),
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


def reserve_counts(c,ledger,reserves):
    require(len(c)==2 and ledger.n.sum()==reserves.n.sum() and
            ledger.accepted.sum()==reserves.accepted.sum() and
            ledger.daylight.sum()==reserves.loc[reserves.kind!='NIGHT','wanted'].sum() and
            reserves.wanted.sum()==c.n.sum() and
            (reserves.strict+reserves.wanted_lost+reserves.own_denial==reserves.wanted).all(),
            'two cash ledgers')


def attempts(tables):
    moves=tables['moves']
    rights=tables['delay']
    parts=tables['components']
    cash=tables['reserve']
    states=tables['states']
    require(len(states)==96 and not states.duplicated(['book','part','state']).any(),'retry inventory')
    require(len(tables['differences'])==216,'all pairs')
    for row in states.itertuples():
        require(row.supported==(row.dates>=20 and row.stocks>=5) and
                (row.n==0)==pd.isna(row.unit)==pd.isna(row.hurdle),'unit denominator')
        if row.n:
            near(row.net+row.fee,row.gross)
            require(5<=row.hurdle<=10.000000000001,'turnover')
            if row.book.removeprefix('E_') in ('A','MA','OA'):
                require(row.state=='X','X only')
            if row.book.removeprefix('E_') in ('B','MB','OB'):
                require(row.state=='Y','Y only')
    for name in NAMES[1:]:
        c=tables['clock'].loc[tables['clock'].book==name]
        reserves=cash[cash.book==name]
        ledger=rights[rights.book==name]
        reserve_counts(c,ledger,reserves)
        for q in c.itertuples():
            rows=parts[(parts.book==name)&(parts.part==q.part)]
            require(q.n==rows.n.sum(),'campaign population')
            near(math.fsum(rows.net),q.entry_net)
            near(math.fsum(rows.k),q.k)
            near(math.fsum(rows.removed),q.entry_out)
            if name=='E_REF':
                continue
            retry=states[(states.book==name)&(states.part==q.part)]
            again=rows[rows.kind=='AGAIN']
            require(retry.n.sum()==again.n.sum(),'retries')
            near(math.fsum(retry.net),math.fsum(again.net))
            if name.removeprefix('E_')!='N':
                base='E_N' if name.startswith('E_') else 'N'
                extra=tables['differences']
                leg=extra[(extra.a==name)&(extra.b==base)&(extra.part==q.part)]
                require(len(leg)==1,'retry change')
                near(math.fsum(retry.net),leg.entry_net.iat[0])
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


def review(tables,N):
    from r05_adapter import PAPERS
    reconcile(tables)
    omissions=tables['exclusions']
    support=tables['support']
    require(len(support)==88 and len(omissions)==1804 and
            set(support.book)=={p+k for p in ('','E_') for k in LABELS} and
            not support.duplicated(['book','part']).any() and support.required.sum()==40 and
            not omissions.duplicated(['book','part','excluded']).any(),'leave-one-out')
    cuts=tables['attrition']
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
    verify_effects(omissions)
    verify_effects(support)
    attempts(tables)
    return dict(search=adjustment(tables,N),stage=stage(tables),margins=differences(tables))
