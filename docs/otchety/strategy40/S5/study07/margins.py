"""Decompose immutable postings. Entry cohorts and financial dates have separate denominators."""
from collections import defaultdict
from fractions import Fraction as Q
from math import fsum
import pandas as pd

from candidate.numbers import near
from capital05_money import WEIGHT
from r05_adapter import require
from s507.coverage import MONEY,WIDE
from s507.limits import charges,Day
from study07.geometry import Book,bridge
from study07.marks import PARTS,region

NESTED={('A','AJ'),('B','BY'),('C','Q')}
STATE=['COMMON','CHANGED','ADDED','LOST','NEITHER']
COLS='n dates papers sides nominal turn minutes bars censored cross occupied_dates rolled strict strict_net load gross gap body payout fee net rf x marginal residual'.split()


def labels(left,right,one,two,strict=False):
    """Split by ticker, decision date and order type. Do not mix failed and absent orders."""
    groups=defaultdict(list)
    for k in sorted(left[0].keys()|right[0].keys()):
        (x,a),(y,b)=[data[0].get(k,(None,None)) for data in (left,right)]
        def held(t,port):
            if t:
                z=port[t.ticker,t.vhod]
                if not strict or z.strict:
                    return z
            return None
        l,r=held(a,one),held(b,two)
        if l and r:
            v,w=[data[2].proof[z.key] for data,z in ((left,l),(right,r))]
            same=l.key==r.key and v.static==w.static and v.components==w.components
            name='COMMON' if same else 'CHANGED'
        elif l or r:
            name='ADDED' if l else 'LOST'
        else:
            name='NEITHER'
        def cause(order,trade,obj):
            if obj:
                return 'FILLED'
            if trade:
                return 'CASH'
            return order.result if order else 'NO_ORDER'
        groups['NIGHT' if k[2] else 'DAY',name,cause(x,a,l),cause(y,b,r)].append((k,x,y,l,r))
    return groups


def days(ledger):
    data=defaultdict(dict)
    for k,t in ledger.items():
        for v in t.claims:
            data[k[0],v.day][t.night,k[1]]=v.claim
    return data


def contribution(items,calendar,part,axis):
    active=[(t,t.kept(part,axis)) for t in items if t and t.kept(part,axis)]
    subset=[v for t,claims in active for v in claims]
    used=defaultdict(set)
    for t,claims in active:
        for v in claims:
            used[t.key[0],v.day].add((t.night,t.key[1]))
    lookup={(t.key[0],v.day):v.charge for t,claims in active for v in claims}
    marginal=fsum(charges(lookup[k],calendar[k],names)[2] for k,names in used.items())
    sums={k:sum((getattr(v,k) for v in subset),Q()) for k in
          ('gross','gap','body','payout','fee','booked')}
    require(sums['gross']==sums['gap']+sums['body']+sums['payout'],'gross components')
    gross,fee=sums['gross'],sums['fee']
    net=gross-fee
    rf=fsum(v.rf for v in subset)
    load=fsum(v.exp for v in subset)
    starts=[t for t,z in active if part=='R' or t.region==part]
    n=len(starts)
    sides=sum(v.sides for v in subset)
    near(float(fee),sides*WEIGHT*.0005)
    strict_net=fsum(v.booked for t,claims in active if t.strict for v in claims)
    residual=sums['booked']-net
    accumulated=fsum(t.book for t,z in active)-float(sums['booked']) if axis=='entry' else None
    if accumulated is not None:
        near(accumulated/17,0.)
    bars=sum(v.claim.count for v in subset)
    duration=fsum((t.until-t.key[1]).total_seconds()/60 for t in starts)
    row=dict(n=n,dates=len({t.key[1].date() for t in starts}),papers=len({t.key[0] for t in starts}),
        sides=sides,nominal=n*WEIGHT,turn=sides*WEIGHT,minutes=duration if axis=='entry' else None,
        occupied_dates=len({v.day for v in subset if v.claim.count or v.claim.incoming}),
        rolled=sum(t.key[1].date()!=t.until.date() for t in starts),
        bars=bars,censored=sum(pd.isna(t.closing) for t in starts),
        cross=sum(region(t.key[1])!=region(t.claims[-1].day) for t,z in active),
        strict=sum(t.strict for t in starts),strict_net=strict_net,load=load,gross=float(gross),
        gap=float(sums['gap']),body=float(sums['body']),payout=float(sums['payout']),
        fee=float(fee),net=float(net),rf=rf,x=float(net)-rf,marginal=marginal,
        residual=float(residual),accumulated=accumulated,campaigns=len(active))
    for k in ('gross','fee','net','rf','x'):
        row['unit_'+k]=row[k]/(n*WEIGHT) if n else None
    return row,Book(n,Q(load),gross,fee,Q(rf))


def summary(one,cal,part,axis):
    row,book=contribution(one.values(),cal,part,axis)
    return row,book


def strict_money(port,part,axis):
    """Fixed order stream. Recompute the maximum of carry and mean after cash refusals."""
    kept=defaultdict(dict)
    rates={}
    for t in port.values():
        if t.strict:
            for v in t.claims:
                key=t.key[0],v.day
                kept[key][t.night,t.key[1]]=v.claim
                rates[key]=v.charge
    rf=[]
    for k,g in kept.items():
        allocation=charges(rates[k],g,set())[0]
        for (_,stamp),x in allocation.items():
            dt=k[1] if axis=='financial' else stamp
            if part=='R' or region(dt)==part:
                rf.append(x)
    return fsum(rf)


def check(left,right,nested):
    if nested:
        require(left[0].keys()<=right[0].keys() and left[2].proof.keys()<=right[2].proof.keys()
                and all(not row.accepted or right[0][key][0].accepted
                        for key,(row,t) in left[0].items()),'nesting')
    for key in left[2].proof.keys()&right[2].proof.keys():
        l,r=left[2].proof[key],right[2].proof[key]
        require(l.components==r.components and l.static==r.static,'shared path')


def groups_at(a,b,groups,part,axis,cal,whole):
    lines=[]
    net=Q()
    common=Q()
    lost=Q()
    added=Q()
    for (kind,state,l,r),values in sorted(groups.items()):
        deciding=[v for v in values if part=='R' or region((v[1] or v[2]).known)==part]
        sides=[]
        for i,k in enumerate((a,b)):
            items=[v[3+i] for v in values]
            result,m=contribution(items,cal[k],part,axis)
            sides.append(m)
            turn=whole[k][0]['turn']
            lines.append(dict(kind=kind,state=state,reason_left=l,reason_right=r,side=1-i,
                book=k,keys=len(deciding),rights=sum(v[1+i] is not None for v in deciding),
                accepted=sum(bool(v[1+i] and v[1+i].accepted) for v in deciding),
                share=result['turn']/turn if turn else None,**result))
        q=sides[0].net-sides[1].net
        net+=q
        if state=='LOST':
            lost-=q
        elif state=='ADDED':
            added+=q
        else:
            common+=q
    require(net==added-lost+common and net==whole[a][1].net-whole[b][1].net,'decomposition')
    for k in (a,b):
        for field in ('gross','fee','rf','load','strict_net','net','turn','n','bars'):
            near(fsum(z[field] for z in lines if z['book']==k)/17,whole[k][0][field]/17)
    return lines,dict(new=float(added),lost=float(lost),common=float(common))


def exchange(books,audit,differences):
    margins=[]
    total=[]
    delta=differences.set_index(['a','b','part'])
    require(delta.index.is_unique,'money keys')
    cal={k:days(v) for k,v in audit.items()}
    for part in PARTS:
        for axis in ('entry','financial'):
            whole={k:summary(v,cal[k],part,axis) for k,v in audit.items()}
            strict={k:strict_money(v,part,axis) for k,v in audit.items()}
            for a,b in MONEY+WIDE:
                keys=dict(a=a,b=b,part=part,axis=axis)
                left,right=books[a],books[b]
                nested=(a.removeprefix('E_'),b.removeprefix('E_')) in NESTED
                check(left,right,nested)
                groups=labels(left,right,audit[a],audit[b])
                if nested:
                    require(all(s not in ('ADDED','CHANGED') for k,s,l,r in groups),'changed nested trade')
                lines,amount=groups_at(a,b,groups,part,axis,cal,whole)
                margins.extend(dict(keys,**v) for v in lines)
                z=bridge(whole[a][1],whole[b][1])
                fraction=z['ratio']
                if nested:
                    near(float(z['delta']),-amount['lost'])
                v=delta.loc[a,b,part]
                near(float(z['delta'])/17,v.net if axis=='financial' else v.entry_net)
                if axis=='financial':
                    near(float(z['gross'])/17,v.gross)
                    near(float(z['saved'])/17,-v.fee)
                    near(float(whole[a][1].x-whole[b][1].x)/17,v['xs'])
                raw={k:float(q) if q is not None else None for k,q in z.items()}
                out=dict(keys,**amount,**raw,ratio_exact=str(fraction) if fraction is not None else None)
                for k,side in [(a,'left'),(b,'right')]:
                    record=whole[k][0]
                    out[side+'_strict_rf']=strict[k]
                    out[side+'_strict_x']=record['strict_net']-strict[k]
                    out.update({side+'_'+name:record[name] for name in COLS})
                total.append(out)
    require(len(total)==246,'mandatory and diagnostic comparisons')
    extra='accumulated campaigns unit_gross unit_fee unit_net unit_rf unit_x'.split()
    identity='a b part axis kind state reason_left reason_right side book keys rights accepted share'.split()
    return dict(margins=pd.DataFrame(margins,columns=[*identity,*COLS,*extra]),
                exchange=pd.DataFrame(total))
