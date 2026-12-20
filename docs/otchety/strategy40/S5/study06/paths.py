"""Calendars and realized price paths, preserving missing observations and censored sales."""
from collections import defaultdict
from datetime import date
from fractions import Fraction as Q
from math import fsum,log
import numpy as np
import pandas as pd

from candidate.agreement import part
from candidate.numbers import near
from conditional.schedule05 import address
from r05_adapter import PAPERS,require
from s506.schema import REASONS,scale
from study05.orders import positions

LEGS='closing gap pre_open first hour wait_break confirm queue holding'.split()
AUX='same_p same_o prev_minutes gap_minutes opening_minutes hit_minutes wait_minutes hold_minutes visited missed'.split()
COV='abs_gap signed_gap to_six to_twelve prior_width local_width dp du dv dw'.split()


def category(due,stop):
    if pd.isna(stop):
        return 'RIGHT_EDGE'
    require(due<=stop,'early sale')
    if stop.date()>due.date():
        return 'NEXT_DATE'
    if stop==due:
        return 'ON_TIME'
    return 'LATE_'+('BEFORE_1750' if (stop.hour,stop.minute)<(17,50) else
                   'AT_1750' if (stop.hour,stop.minute)==(17,50) else 'AFTER_1750')


def minutes(a,b):
    return (b-a).total_seconds()/60


def derive(f,d,p,first):
    """Known data at 12:00. Separate the prior evening and gap from the next return."""
    prev=pd.Timestamp(f.e)
    close=prev+pd.Timedelta(seconds=f.last_e+600)
    end_core=prev+pd.Timedelta(minutes=1070)
    stamp=pd.Timestamp(d)+pd.Timedelta(seconds=f.open_time)
    slot=pd.Timestamp(address(d,1))
    require(end_core<=close<=stamp<=slot and stamp==first,'FULL clock')
    prices=[f.prev_close,f.p,f.o,f.open1,f.c1,f.c6,f.c11,f.c12]
    require(min(prices)>0 and f.local_low>0 and f.v>0,'unobserved level')
    moves=[log(b/a) for a,b in zip(prices,prices[1:])]
    near(fsum(moves[1:]),log(f.c12/f.p))
    require(stamp!=slot or f.o==f.open1,'opening mismatch')
    hit=minutes(stamp,pd.Timestamp(address(d,f.first+1))) if f.first else None
    facts=dict(zip(LEGS[:7],moves))
    facts.update(prior=f.p,c12=f.c12,same_p=int(f.p==f.prev_close),same_o=int(f.o==f.open1),
                 prev_minutes=minutes(end_core,close),gap_minutes=minutes(close,stamp),
                 opening_minutes=minutes(stamp,slot),hit_minutes=hit)
    facts.update(abs_gap=abs(f.gap),signed_gap=f.gap,to_six=log(f.c6/f.o),to_twelve=log(f.c12/f.o),
                 prior_width=log(f.u/f.l),local_width=log(f.v/f.local_low),
                 dp=log(f.z/f.p),du=log(f.z/f.u),dv=log(f.z/f.v),dw=log(f.z/f.w))
    return facts


def calendar(ctx,positions):
    bans={(r.ticker,r.vremya) for r in positions[positions.zapret_div].itertuples()}
    full={}
    for p,b in positions.groupby('ticker',sort=False):
        for d,r in b.groupby('den',sort=False):
            full[d.date(),p]=(pd.Timestamp(r.vremya.iat[0]),pd.Timestamp(r.vremya.iat[-1]),
                              int(r['div'].gt(0).any()),float(r['div'].sum()))
    observations={}
    rows=[]
    for f in ctx.itertuples():
        d=date.fromisoformat(f.date)
        p=f.ticker
        e=date.fromisoformat(f.e) if f.e else None
        delta=(d-e).days if e else 0
        weekdays=int(np.busday_count(e,d))-1 if e else 0
        weekend=delta-1-weekdays if e else 0
        own=[date.fromisoformat(x) for x in (f.own_e,f.own_f) if x]
        missing=sum((date.fromisoformat(k),p) not in full for k in (f.e,f.f) if k)
        require(bool(f.ban)==((p,address(d,12)) in bans),'ban at decision')
        one=full.get((d,p))
        paid=one[2] if one else 0
        switched=bool(e and scale(p,e)!=scale(p,d))
        if not f.missing:
            require(full[e,p][1]==pd.Timestamp(e)+pd.Timedelta(seconds=f.last_e),'last close')
            facts=derive(f,d,p,one[0])
            facts.update(early=int(f.open_time<36000),paid=paid,shift=int(switched),
                         skip=int(weekdays>0),weekend=int(weekend>0))
            observations[d,p]=facts
        rows.append((part(f.date),p,f.missing,int(len(own)<2),int(missing>0),
            int(any(x.weekday()>4 for x in own)),int(any(x not in (f.e,f.f) for x in (f.own_e,f.own_f) if x)),
            int(bool(f.current&1)),int(0<=f.open_time<36000),
            int(f.full_e>f.core_e),int(f.full_f>f.core_f),int(f.last_e>63600),
            int(f.last_f>63600),int(f.zero!=0),int(f.zeros_e>0),int(f.zeros_f>0),int(switched),
            paid,int(weekend>0),int(weekdays>0),weekdays,weekend,int(f.ban),
            f.full_e,f.full_f,f.core_e,f.core_f,int(bool(f.current&2048)),
            int(bool(f.current&2048) and not f.ban),int(f.open_time>=0 and not (f.current&1)),
            int(f.diff_numeric),int(f.diff_band),int(f.diff_grid),int(f.diff_cross),int(f.diff_ready)))
    names=('part ticker mask short_own lost_common weekend_own extra_own one early outside_e outside_f '
           'evening_e evening_f zero zero_e zero_f shift paid weekend skip missed weekdays_end ban '
           'full_e full_f core_e core_f seen12 free12 opening_without_one '
           'changed_price changed_band changed_grid changed_cross changed_ready').split()
    data=pd.DataFrame(rows,columns=names)
    data['n']=1
    masks=data.groupby(['part','mask']).size().rename('n').reset_index()
    windows=data.drop(columns=['mask']).groupby(['part','ticker']).sum().reset_index()
    require(len(windows)==34 and len(data)==int(windows.n.sum())==int(masks.n.sum())==31042,'calendar')
    funnels=[]
    for region,r in data.groupby('part'):
        past=0
        for i,k in enumerate(REASONS):
            denied=(r['mask']&(1<<i))>0
            remaining=(r['mask']&past)==0
            funnels.append((region,k,i,len(r),int(denied.sum()),int((remaining&denied).sum()),
                            int((remaining&~denied).sum())))
            past|=1<<i
    require(len(observations)==sum(q[-1] for q in funnels if q[1]=='ban'),'unmatched readiness')
    return dict(windows=windows,barriers=masks,funnel=pd.DataFrame(funnels,columns=
                'part cause step total failures lost left'.split())),observations


def complete(study,t,axis,bar_count):
    i=axis.get_loc(t.vhod)
    sold=pd.notna(t.vyhod)
    j=axis.get_loc(t.vyhod) if sold else len(axis)
    require(0<=i<j and j-i==bar_count,'position lifetime')
    out=dict(study)
    entry,price=t.vhod,t.cena_vhoda
    d=entry.date()
    require(entry==address(d,14),'entry moved')
    final=study['prior']
    # Previous close to order price is the sum of all observed legs except closing.
    out['queue']=log(price/study['c12'])
    before=fsum(out[k] for k in LEGS[1:8])
    near(before,log(price/final))
    out.update(wait_minutes=minutes(address(d,13),entry),visited=bar_count,
               missed=None,holding=None,hold_minutes=None,before=before)
    if sold:
        hold=log(t.cena_vyhoda/price)
        near(before+hold,log(t.cena_vyhoda/final))
        expected=pd.date_range(entry,t.vyhod,inclusive='left',freq='10min')
        observed=axis[i:j]
        # Distinguish the fixed weekday grid from overnight and out-of-session FULL.
        grid=expected[(expected.weekday<5)&(expected.hour>=10)&(expected.hour<19)]
        out.update(holding=hold,hold_minutes=minutes(entry,t.vyhod),
                   missed=len(grid.difference(observed)))
    return out


def aggregates(result):
    fields='part kind reason'.split()
    nums=('n accepted wanted strict denied need_full full_deficit reserve_denied reserve_deficit '
          'full_before shadow_before different retained_net').split()
    df=pd.DataFrame(result,columns=fields+nums)
    require((df.wanted==df.strict+df.denied).all(),'reservation accounting')
    return df.groupby(fields,as_index=False)[nums].sum()


def cash_checks(tables,role):
    # Reader has replayed both original chains. Check the no-credit balance at order time here.
    cash={(r.ticker,r.vhod):r for r in tables['cash'].itertuples()}
    balances={}
    result=[]
    orders,_=positions(tables)
    for (p,d,k),(r,x) in sorted(orders.items(),key=lambda item:(item[0][0],item[1][0].known)):
        prior=balances.get(p,Q(1))
        available=prior>=1
        strict=False
        if x is not None:
            v=cash.pop((p,r.entry))
            require(v.before==float(prior) and v.buy==available,'cash start')
            if available:
                strict=True
                if pd.isna(x.vyhod):
                    balances[p]=prior-1
                elif role=='author':
                    balances[p]=prior-1+Q(1999,2001)*Q(str(x.cena_vyhoda))/Q(str(x.cena_vhoda))
                else:
                    units=Q(2000,2001)/Q(repr(x.cena_vhoda))
                    balances[p]=prior+units*Q(repr(x.cena_vyhoda))*Q(1999,2000)-1
            require(float(balances.get(p,Q(1)))==v.after,'cash end')
        denied=r.accepted and not available
        result.append((part(d),k,r.result,1,int(r.accepted),int(bool(x)),int(strict),
            int(bool(x) and not strict),int(r.full_short),r.full_need,int(denied),
            float(1-prior) if denied else 0.,r.original_free,float(prior) if r.accepted else 0.,
            int(r.accepted and r.original_free!=float(prior)),x.rezultat/17 if strict else 0.))
    require(not cash,'unmatched cash transaction')
    return aggregates(result)


def summary(points,dimensions,columns):
    data=[]
    for k,g in sorted(points.items()):
        measures=[]
        for field in columns:
            values=[a[field] for a in g if a[field] is not None]
            measures.extend((len(values),fsum(values) if values else None))
        data.append((*k,len(g),*measures))
    return pd.DataFrame(data,columns=dimensions+['n']+[k+s for k in columns for s in ('_n','_sum')])


def chronology(tables,role,known,book,motion):
    bins=defaultdict(list)
    anchors=defaultdict(list)
    flow=defaultdict(list)
    timing=defaultdict(list)
    frame=tables['positions']
    axes={p:pd.DatetimeIndex(b.vremya) for p,b in frame.groupby('ticker',sort=False)}
    bans={(r.ticker,r.vremya) for r in frame[frame.zapret_div].itertuples()}
    swapped={(r.ticker,r.vhod) for r in tables['best5_selected'].itertuples()}
    recorded={(r.ticker,r.vhod):r for r in tables['trades'].itertuples()}
    for r in tables['requests'].itertuples():
        d=r.known.date()
        p=r.ticker
        region=part(str(d))
        sale='NOT_FILLED'
        if not r.night:
            require((d,p) in known and r.known==address(d,13) and r.target==r.expires==address(d,14)
                    and r.due==address(d,45) and (p,address(d,12)) not in bans,'day clock')
            if r.accepted:
                if r.target in axes[p]:
                    require((r.result=='BAN')==((p,r.target) in bans) and
                            (pd.notna(r.entry) or r.result=='BAN'),'blocked purchase')
                else:
                    require(r.result in ('EXPIRED','PENDING'),'missing opening')
        if pd.notna(r.entry):
            trade=recorded.pop((p,r.entry))
            sale=category(r.due,r.exit)
            net=trade.rezultat
            removed=net if (p,r.entry) in swapped else 0.
            fee=trade.ves*.0005*(1+int(pd.notna(r.exit)))
            anchors[region,r.kind,sale].append((d,p,net,fee,removed))
            if not r.night:
                a=complete(known[d,p],trade,axes[p],trade.barov)
                a['net']=net
                a['positive']=int(net>0)
                motion[book,d,p]=a
                flow[(region,a['early'],a['paid'],a['shift'],a['skip'],a['weekend'],sale)].append(a)
                timing[(region,int(a['prev_minutes']==0),int(a['opening_minutes']==0),
                        a['same_p'],a['same_o'])].append(a)
        bins[region,r.known.year,r.kind,r.result,sale].append((d,p,r.accepted))
    require(not recorded,'unclassified trade')
    delays=[(*key,len(g),len({x[0] for x in g}),len({x[1] for x in g}),sum(x[2] for x in g))
            for key,g in sorted(bins.items())]
    components=[]
    for key,g in sorted(anchors.items()):
        net,fee,removed=[fsum(v[i] for v in g)/17 for i in (2,3,4)]
        components.append((*key,len(g),len({v[0] for v in g}),len({v[1] for v in g}),net,
                           net+fee,fee,removed,net-removed))
    near(fsum(g[-5] for g in components),fsum(tables['trades'].rezultat)/17)
    near(fsum(g[-2] for g in components),fsum(tables['best5_selected'].rezultat)/17)
    return dict(delay=pd.DataFrame(delays,columns='part year kind reason sale n dates tickers accepted'.split()),
                components=pd.DataFrame(components,columns='part kind sale n dates tickers net gross fee removed k'.split()),
                path=summary(flow,'part early paid shift skip weekend sale'.split(),LEGS+['before','net','positive']),
                timing=summary(timing,'part at_core at_start same_p same_o'.split(),AUX[2:]),
                reserve=cash_checks(tables,role))
