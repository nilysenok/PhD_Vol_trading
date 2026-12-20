"""Fixed entries, observed opening exits and marks on the same FULL clock."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from math import fsum
import numpy as np
import pandas as pd

from candidate.numbers import near
from capital05_money import WEIGHT
from r05_adapter import TRADE,require
from s504.prefix import split
from s507.limits import Bar,Day,Load,Amount,charges,choices,best,target
from study07.geometry import YEARS

PARTS=('R1','R2','R')
YEAR={'R1':4,'R2':3,'R':7}
OPTIONS='actual hold price gross net x upper_gross upper_net upper_x'.split()


@dataclass(frozen=True)
class Slice:
    day: object
    claim: Load
    charge: Day
    rf: float
    exp: float
    gross: Q
    gap: Q
    body: Q
    payout: Q
    fee: Q
    booked: Q
    sides: int


@dataclass
class Trade:
    key: tuple
    night: bool
    closing: object
    book: float
    strict: bool
    claims: list
    upper: dict
    until: object=None

    @property
    def region(self):
        return region(self.key[1])

    def kept(self,part,axis):
        if part=='R':
            return self.claims
        if axis=='entry':
            return self.claims if self.region==part else []
        require(axis=='financial','axis')
        return [v for v in self.claims if region(v.day)==part]


def region(t):
    return 'R1' if t.year<=2018 else 'R2'


def packed(block):
    return sum(map(Q,block.tolist()),Q())


def prepare(frame,orders,rates):
    axis=pd.DatetimeIndex(frame.vremya)
    days,begin,n=np.unique(frame.den.to_numpy(),return_counts=True,return_index=True)
    locs=np.repeat(np.arange(len(n)),n)
    data=split(frame)
    by_day=defaultdict(dict)
    bounds={}
    for k,row in orders.items():
        i=axis.get_loc(k[1])
        sold=pd.notna(row.closing)
        end=axis.get_loc(row.closing) if sold else len(frame)
        require(i<end and (not i or data[i-1,0]==0) and (not sold or data[end,0]==0)
                and (data[i:end,0]==WEIGHT).all(),'shared transition')
        stop=end+int(sold)
        row.until=axis[stop-1]
        bounds[k]=(i,stop,sold)
        for j in range(locs[i],locs[stop-1]+1):
            lo=max(i,begin[j])
            hi=min(stop,begin[j]+n[j])
            by_day[j][row.night,k[1]]=k,Load(int(i<begin[j]),int(min(hi,end)-lo)),data[lo:hi]
    base=defaultdict(dict)
    for j,g in by_day.items():
        dt=pd.Timestamp(days[j])
        day=Day(int(n[j]),float(rates[dt]))
        inputs={id:v[1] for id,v in g.items()}
        allocated,total,_=charges(day,inputs,set())
        exposure=charges(Day(day.length,1.),inputs,set())[0]
        all_held=Load(sum(x.incoming for x in inputs.values()),sum(x.count for x in inputs.values()))
        near(total,day.charge(all_held))
        for id,(k,load,block) in g.items():
            other=Load(all_held.incoming-load.incoming,all_held.count-load.count)
            base[k][dt.date()]=Day(day.length,day.rate,other)
            gap,div,body,fee,net=[packed(block[:,c]) for c in range(2,7)]
            sides=int((block[:,5]>0).sum())
            near(sides*.0005*WEIGHT,float(fee))
            orders[k].claims.append(Slice(dt,load,day,allocated[id],exposure[id],gap+div+body,
                                         gap,body,div,fee,net,sides))
    cols=[frame[k].to_numpy() for k in ('open','close','div')]
    for k,(i,stop,sold) in bounds.items():
        obj=orders[k]
        if obj.night:
            continue
        tape=[Bar(axis[h],*(float(c[h]) for c in cols)) for h in range(i,stop)]
        variants=list(choices(tape,base[k],sold))
        whole=best(variants)
        require(whole['observed']==len(tape)-1 and whole['actual'].sale==sold,'exit set')
        obj.upper['R']=whole
        for num,p in enumerate(PARTS[:2],1):
            if obj.kept(p,'financial'):
                obj.upper[p]=best(variants,num)
                actual=whole['actual'].get(num)
                for col in ('gross','fee','rf'):
                    near(getattr(actual,col),fsum(getattr(v,col) for v in obj.kept(p,'financial')))
        near(obj.book,whole['actual'].amount.net)


def evaluate(items,part,axis):
    """For financial parts only, optimize the contribution on the indicated financial dates."""
    for item in items:
        if not item.kept(part,axis) or item.night:
            continue
        view=part if axis=='financial' else 'R'
        selection=item.upper[view]
        actual=selection['actual']
        require(selection['upper_gross'].get(PARTS.index(view)+1 if view!='R' else 0).gross>=
                actual.get(PARTS.index(view)+1 if view!='R' else 0).gross,'upper below actual')
        yield item,selection,0 if view=='R' else PARTS.index(view)+1


def maximum(items,rights):
    dims='part outcome criterion'.split()
    metrics='index minutes skipped price dividend gross fee rf net x ratio'.split()
    signs=['{}_{}'.format(k,s) for k in ('gross','net','x') for s in ('positive','zero','negative')]
    out=[]
    for part in PARTS:
        groups=defaultdict(list)
        for t,opts,num in evaluate(items,part,'entry'):
            state=('OPEN' if pd.isna(t.closing) else 'CLOSED' if
                   t.key[1].date()==t.closing.date() else 'ROLLED')
            groups[state].append((opts,t.key[1]))
        for state,rows in sorted(groups.items()):
            for name in OPTIONS:
                subset=[(a[name],start) for a,start in rows if a[name] is not None]
                counts=Counter()
                accum=defaultdict(list)
                for choice,start in subset:
                    minutes=(choice.stamp-start).total_seconds()/60
                    amount=choice.amount
                    for col in ('gross','net','x'):
                        m=getattr(amount,col)
                        counts[col+('_positive' if m>0 else '_negative' if m<0 else '_zero')]+=1
                    for k,v in zip(metrics,(choice.index,minutes,minutes/10-choice.index,
                           choice.price,choice.dividend,amount.gross,amount.fee,amount.rf,
                           amount.net,amount.x,amount.ratio)):
                        if v is not None:
                            accum[k].append(v)
                sales=sum(bool(a['observed']) for a,start in rows)
                out.append([part,state,name,len(rows),rights[part],sales,len(subset),len(rows)-len(subset),
                    sum(not c.sale for c,t in subset),sum(a['observed'] for a,t in rows),
                    *(counts[k] for k in signs),
                    *(z for k in metrics for z in (len(accum[k]),fsum(accum[k]) if accum[k] else None))])
    return pd.DataFrame(out,columns=dims+'buys rights available n missing held openings'.split()
                        +signs+[k+z for k in metrics for z in ('_n','_sum')])


def goal(items,rights,part,axis):
    selected=list(evaluate(items,part,axis))
    day=[v for t in items if not t.night for v in t.kept(part,axis)]
    night=[v for t in items if t.night for v in t.kept(part,axis)]
    years=YEAR[part]
    G,F,L=[fsum(getattr(v,c) for v in day) for c in ('gross','fee','rf')]
    evening,paid,cost=[fsum(getattr(v,c) for v in night) for c in ('gross','fee','rf')]
    goal=.018*17*years
    n=sum(not t.night and (part=='R' or t.region==part) for t in items)
    N=len(selected)
    require(n<=N and n<=rights[part],'purchase count')
    upper={k:fsum(getattr(opts['upper_'+k].get(num),k) for t,opts,num in selected) for k in ('gross','net')}
    near(G,fsum(opts['actual'].get(num).gross for t,opts,num in selected))
    near(F,fsum(opts['actual'].get(num).fee for t,opts,num in selected))
    need=max(0.,goal-(evening-paid))
    required=n*need/(G-F) if n and G>F else None
    return dict(part=part,axis=axis,years=years,rights=rights[part],buys=n,campaigns=N,
        censored=sum(pd.isna(t.closing) for t,a,j in selected),carry=N-n,
        sold_candidates=sum(a['observed']>0 for t,a,j in selected),
        held_gross=sum(not a['upper_gross'].sale for t,a,j in selected),
        held_net=sum(not a['upper_net'].sale for t,a,j in selected),
        gross=G,fee=F,rf=L,net=G-F,x=G-F-L,night_gross=evening,night_fee=paid,night_rf=cost,
        target=goal,actual_gap=G-F+evening-paid-goal,upper_gross=upper['gross'],upper_net=upper['net'],
        pre_gap=upper['gross']+evening-goal,net_gap=upper['net']+evening-paid-goal,
        day_only_pre_gap=upper['gross']-goal,day_only_net_gap=upper['net']-goal,
        need_gross=target(n,years,0.,evening),need_paid=target(n,years,F,evening-paid),
        required=required,frequency=required/rights[part] if required is not None and rights[part] else None)


def scan(tables,source,name):
    known=source[0]
    amounts=source[5]
    strict={(v.ticker,v.vhod):v.buy for v in tables['cash'].itertuples()}
    financial=pd.DatetimeIndex(sorted(tables['dni'].loc[lambda d:d.den>=TRADE,'den'].unique()))
    rate=tables['rate'].set_index('date').rate.reindex(financial)
    daily=(rate*financial.to_series().diff().dt.days.fillna(1)/365).to_dict()
    by=defaultdict(dict)
    result={}
    rights=Counter()
    for (p,d,night),(o,t) in known.items():
        if not night:
            rights[region(o.known)]+=1
            rights['R']+=1
        if t:
            key=p,t.vhod
            a=Trade(key,night,t.vyhod,t.rezultat,bool(strict[key]),[],{})
            by[p][key]=result[key]=a
    require(result.keys()==strict.keys()==amounts.keys(),'purchase coverage')
    for p,b in tables['positions'].groupby('ticker',sort=False):
        if p in by:
            prepare(b,by[p],daily)
    for key,t in result.items():
        for k in ('gross','fee','rf'):
            near(fsum(getattr(s,k) for s in t.claims),getattr(amounts[key],k))
        require(sum(s.booked for s in t.claims)==source[2].proof[key].exact,'signed money')
    totals={}
    if name!='E_REF':
        values=list(result.values())
        totals['maxima']=maximum(values,rights)
        totals['targets']=pd.DataFrame([goal(values,rights,p,axis) for p in PARTS
                                         for axis in ('entry','financial')])
    return result,totals
