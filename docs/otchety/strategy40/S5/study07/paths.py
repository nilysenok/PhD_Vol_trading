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
from study07.prefixes import calendar,derive,COV,LEGS,AUX
from study05.orders import positions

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


def complete(study,t,axis,bar_count):
    i=axis.get_loc(t.vhod)
    sold=pd.notna(t.vyhod)
    j=axis.get_loc(t.vyhod) if sold else len(axis)
    require(0<=i<j and j-i==bar_count,'position lifetime')
    out=dict(study)
    entry,price=t.vhod,t.cena_vhoda
    d=entry.date()
    require(entry==address(d,8),'entry moved')
    final=study['prior']
    # Previous close to order price is the sum of all observed legs except closing.
    out['queue']=log(price/study['c6'])
    before=fsum(out[k] for k in LEGS[1:-1])
    near(before,log(price/final))
    out.update(wait_minutes=minutes(address(d,7),entry),visited=bar_count,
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
    opens={p:rows.open.to_numpy() for p,rows in frame.groupby('ticker',sort=False)}
    for r in tables['requests'].itertuples():
        d=r.known.date()
        p=r.ticker
        region=part(str(d))
        sale='NOT_FILLED'
        if not r.night:
            require((d,p) in known and r.known==address(d,7) and r.target==r.expires==address(d,8)
                    and r.due==address(d,45) and (p,address(d,6)) not in bans,'day clock')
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
                a=complete(derive(*known[d,p],book),trade,axes[p],trade.barov)
                noon=address(d,14)
                middle=opens[p][axes[p].get_loc(noon)] if noon in axes[p] else None
                a['noon']=a['after_noon']=None
                if middle is not None:
                    a['noon']=log(middle/trade.cena_vhoda)
                    if pd.notna(r.exit):
                        a['after_noon']=log(trade.cena_vyhoda/middle)
                        near(a['noon']+a['after_noon'],a['holding'])
                a['no7']=int(address(d,7) not in axes[p])
                a['turn']=trade.ves*(1+int(pd.notna(r.exit)))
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
                path=summary(flow,'part early paid shift skip weekend sale'.split(),LEGS+COV+['before','net','positive']),
                timing=summary(timing,'part at_core at_start same_p same_o'.split(),AUX[2:]),
                reserve=cash_checks(tables,role))
