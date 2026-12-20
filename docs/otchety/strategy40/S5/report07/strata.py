"""Reconstruct support, lost windows, exclusions, cost and conditions independently of the book."""
from fractions import Fraction as Q
import json
import math
import pandas as pd
from candidate.numbers import near,require
from capital05_money import WEIGHT
from r05_adapter import PAPERS
from s507.coverage import CONTROLS,MONEY,WIDE,FIELDS
from report07.cuts import PAIRS,REQUIRED,status,good,TARGET
from study07.geometry import YEARS,COMPARE,BOUND,keys


def state(usable,failed,absent,unstable):
    if failed:
        return 'REJECT'
    if absent or not usable:
        return 'INSUFFICIENT'
    if unstable:
        return 'UNSTABLE'
    return 'POSITIVE'


def stage(tables):
    money=tables['differences'].set_index(['a','b','part'])
    cover=tables['support'].set_index(['book','part'])
    tests=tables['exclusions']
    scores=tables['scores'].set_index('book')
    clock=tables['clock'].set_index(['book','part'])
    require(money.index.is_unique and set(COMPARE)<=set(money.index),'money pairs')
    out=[]
    for prefix in ('','E_'):
        for idea,control in PAIRS.items():
            a,b=prefix+idea,prefix+control
            for r in YEARS:
                v=money.loc[a,b,r]
                needed={x:cover.loc[prefix+x,r] for x in REQUIRED[idea]}
                omitted=tests[(tests.part==r)&tests.book.isin([prefix+x for x in needed])]
                after={q.label+'/'+q.excluded:q for q in omitted.itertuples() if q.excluded.isdigit()}
                require(len(after)==len(needed)*len(YEARS[r]),'year exclusions')
                all_tests={**needed,**after}
                controls=[prefix+x for x in CONTROLS[idea]]
                if prefix:
                    controls.append('E_REF')
                absent=[k for k in [a,*controls] if not clock.at[(k,r),'n'] or
                        (k!='E_REF' and not clock.at[(k.removeprefix('E_'),r),'n'])]
                failed=[c for c in controls if c not in absent and a not in absent
                        and not good(money.loc[a,c,r])]
                flags=[scores.at[a,'gate_'+q] for q in ('sh','positive','w5','dd','measure')]
                base=None if any(pd.isna(x) for x in flags) else sum(map(int,flags))
                misses=[x for x,q in all_tests.items() if q.status!='SUPPORTED']
                unstable=[x for x,q in all_tests.items() if q.weight and not q.agreement]
                rejected=[x for x,q in all_tests.items() if q.status=='SUPPORTED' and q.sign<=0]
                day_n=int(clock.at[(idea,r),'n'])
                day=bool(clock.at[(idea,r),'net']>0 and clock.at[(idea,r),'x']>0) if day_n else None
                decision=state(not misses,failed or rejected or day is False,absent,unstable)
                out.append(dict(book=a,control=b,part=r,required=status(list(needed.values())),
                    years=status(list(after.values())),decision=decision,
                    eligible=len(needed),sufficient=sum(q.status=='SUPPORTED' for q in needed.values()),
                    year_eligible=len(after),year_sufficient=sum(q.status=='SUPPORTED' for q in after.values()),
                    underpowered=','.join(misses),unstable=','.join(unstable),rejected=','.join(rejected),
                    net=v.net,x=v['xs'],k=v.k,clean=v.clean,gross=v.gross,
                    money=False if failed else None if absent else True,
                    failed=','.join(failed),no_fills=','.join(absent),
                    primary=None if a in absent or b in absent else good(v),
                    evening=good(money.loc[a,'E_REF',r]) if prefix and not {a,'E_REF'}.intersection(absent) else None,
                    day=day,day_fills=day_n,reference=base,target=sum(int(scores.at[a,'target_'+q]) for q in TARGET)))
    result=pd.DataFrame(out)
    require(len(result)==12,'stage coverage')
    rank=['REJECT','INSUFFICIENT','UNSTABLE','POSITIVE']
    for c in 'ABC':
        mask=result.book.isin([c,'E_'+c])
        value=min(result.loc[mask,'decision'],key=rank.index)
        result.loc[mask,'combined_status']=value
    return result


def fractions(v):
    if v.weight:
        a,b=[list(map(Q,z)) for z in json.loads(v.means)]
        return [v.weight*x for x in [*a,*b,*[y-x for x,y in zip(a,b)]]]
    return [Q()]*9


def check_exclusions(full,subset,pieces):
    for group in (list(map(str,YEARS[full.part])),PAPERS):
        delta=[r for r in subset if r.excluded in group]
        require(len(delta)==len(group) and sum(r.weight for r in delta)==(len(group)-1)*full.weight,
                'mass after omissions')
        totals=[sum(z) for z in zip(*(fractions(r) for r in delta))]
        require(totals==[(len(group)-1)*z for z in fractions(full)],'exact sum after omissions')
        for s in delta:
            index=1 if s.excluded.isdigit() else 0
            require(full.weight-s.weight==sum(m for key,m in pieces.items()
                    if str(key[index])==s.excluded),'mass removed')


def cell_totals(tables):
    all_rows=tables['cells']
    shapes=tables['shapes'].set_index(['book','part','side','stage'])
    full=tables['support']
    restricted=tables['complete']
    excluded=tables['exclusions']
    keys(list(zip(restricted.book,restricted.part)),list(zip(full.book,full.part)))
    require(len(all_rows)==sum(full.cells+full.common),'observed sides')
    totals=0
    for v in full.itertuples():
        rows=all_rows[(all_rows.book==v.book)&(all_rows.part==v.part)]
        pieces={}
        for q in rows.itertuples():
            key=(q.ticker,q.year,q.early,q.j,q.length)
            require(q.year in YEARS[v.part] and q.ticker in PAPERS and q.side in (0,1)
                    and 1<=q.j<=5 and (v.label.endswith('_R')==(q.length>0))
                    and 0<=q.length<=(23 if v.label=='C_R' else 5),'cell coordinates')
            require(q.n>0 and q.opposite>=0 and q.mass==min(q.n,q.opposite) and Q(q.weight)==Q(q.mass,q.n),
                    'cell weights')
            pair=pieces.setdefault(key,{})
            require(q.side not in pair,'duplicate side')
            pair[q.side]=q
        masses={}
        for key,pair in pieces.items():
            for i,r in pair.items():
                require(r.opposite==(pair[1-i].n if 1-i in pair else 0),'opposite side')
                masses[key]=r.mass
        require(sum(masses.values())==v.weight and len(masses)==v.cells and
                sum(m>0 for m in masses.values())==v.common,'cells')
        for i in (0,1):
            side=rows[rows.side==i]
            require(side.n.sum()==getattr(v,'raw'+str(i)+'_n') and
                    side.loc[side.mass>0,'n'].sum()==getattr(v,'matched'+str(i)+'_n'),'cell counts')
            for field in (*FIELDS,'x'):
                payments=[]
                if v.weight and field in FIELDS[:3]:
                    nominal=shapes.at[(v.book,v.part,i,'weighted'),'nominal_'+field]
                    require(Q(nominal)==Q(json.loads(v.means)[i][FIELDS.index(field)]),'support link')
                for z in side.itertuples():
                    mean=Q(getattr(z,'mean_'+field))
                    require(mean*Q(WEIGHT)*z.n==Q(getattr(z,'sums_'+field)),'weighted level')
                    amount=getattr(z,'contribution_'+field)
                    if z.mass:
                        require(Q(amount)*v.weight==mean*z.mass,'cell contribution')
                        payments.append(Q(amount))
                    else:
                        require(pd.isna(amount),'unmatched contribution')
                if v.weight:
                    require(sum(payments)==Q(shapes.at[(v.book,v.part,i,'weighted'),'nominal_'+field]),
                            'weighted contribution')
        group=excluded[(excluded.book==v.book)&(excluded.part==v.part)]
        check_exclusions(v,list(group.itertuples()),masses)
        totals+=len(rows)
    require(totals==len(all_rows),'orphan cell')


def decomposition(tables):
    target=tables['targets']
    keys(list(zip(target.book,target.part,target.axis)),BOUND)
    times=tables['clock'].set_index(['book','part'])
    for row in target.itertuples():
        near(row.net,row.gross-row.fee)
        near(row.x,row.net-row.rf)
        near(row.actual_gap,row.net+row.night_gross-row.night_fee-row.target)
        near(row.pre_gap,row.upper_gross+row.night_gross-row.target)
        near(row.net_gap,row.upper_net+row.night_gross-row.night_fee-row.target)
        require(row.upper_gross+2e-12>=row.gross and row.upper_net+2e-12>=row.net
                and row.buys<=row.rights and row.campaigns==row.buys+row.carry,'exit upper')
        k='net' if row.axis=='financial' else 'entry_net'
        booked=times.loc[row.book,k].sum() if row.part=='R' else times.at[(row.book,row.part),k]
        near((row.net+row.night_gross-row.night_fee)/17,booked)
    eq=tables['exchange']
    keys(list(zip(eq.a,eq.b,eq.part,eq.axis)),[(*q,k) for q in COMPARE for k in ('entry','financial')])
    groups=tables['margins']
    for v in eq.itertuples():
        near(v.delta,v.gross+v.saved)
        near(v.delta,v.new-v.lost+v.common)
        near(v.delta,v.left_net-v.right_net)
        if v.delta:
            require(v.ratio==float(Q(v.ratio_exact)),'fee share')
            near(v.saved,v.ratio*v.delta)
        else:
            require(pd.isna(v.ratio) and pd.isna(v.ratio_exact),'zero denominator')
        if v.left_n and v.right_n:
            near(v.frequency+v.quality,v.delta)
        else:
            require(pd.isna(v.frequency) and pd.isna(v.quality),'empty cohort')
        for name in ('net','x'):
            value=getattr(v,'same_'+name)
            if v.left_load and v.right_load:
                near(value,(getattr(v,'left_'+name)/v.left_load-getattr(v,'right_'+name)/v.right_load)
                    *min(v.left_load,v.right_load))
            else:
                require(pd.isna(value),'zero exposure')
        a=groups[(groups.a==v.a)&(groups.b==v.b)&(groups.axis==v.axis)&(groups.part==v.part)]
        for side,tag in [(0,'right'),(1,'left')]:
            side_rows=a[a.side==side]
            for field in ('n','bars','turn','nominal','net','x','rf','fee','strict_net','strict'):
                near(math.fsum(side_rows[field])/17,getattr(v,tag+'_'+field)/17)
