"""Chronological diagnostics from saved books only. No alternative order execution."""
from collections import defaultdict
from fractions import Fraction as Q
from math import fsum,log
import pandas as pd
from candidate.agreement import part
from candidate.numbers import near
from r05_adapter import require
from s505.schema import SLOTS
from study05.orders import positions


def windows(ctx):
    rows=[]
    for t in SLOTS:
        for (reg,flag),g in ctx.groupby([ctx.date<'2019','w'+str(t)]):
            rows.append(dict(part='R1' if reg else 'R2',t=t,flag=flag,n=len(g),
                 dates=g.date.nunique(),papers=g.ticker.nunique(),chosen=int((g.t==t).sum()),
                 later=int(((g.t<t)&(g.t>0)&(flag=='Q')).sum()),
                 changed=int(g.diff_window.sum())))
    require(sum(q['n'] for q in rows)==31042*6,'incomplete window coverage')
    return pd.DataFrame(rows)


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


def cash_checks(tables,role):
    """Diagnose acceptance separately from the original no-credit projection at actual entry."""
    shadow={(r.ticker,r.vhod):r for r in tables['cash'].itertuples()}
    orders,_=positions(tables)
    result=[]
    balances={}
    states={}
    for (p,d,k),(r,x) in sorted(orders.items(),key=lambda item:(item[0][0],item[1][0].known)):
        prior=balances.get(p,Q(1))
        available=prior>=1
        strict_buy=False
        if x is not None:
            v=shadow.pop((p,r.entry))
            require(v.before==float(prior) and v.buy==available,'cash start')
            if available:
                strict_buy=True
                if pd.isna(x.vyhod):
                    balances[p]=prior-1
                elif role=='author':
                    balances[p]=prior-1+Q(1999,2001)*Q(str(x.cena_vyhoda))/Q(str(x.cena_vhoda))
                else:
                    units=Q(2000,2001)/Q(repr(x.cena_vhoda))
                    balances[p]=prior+units*Q(repr(x.cena_vyhoda))*Q(1999,2000)-1
            require(float(balances.get(p,Q(1)))==v.after,'cash end')
        if k=='FIRST':
            states[p,d]='X' if available and r.result=='CANCEL' else (
                'Y' if strict_buy and r.result=='CLOSED' else '')
        actual=r.state
        accessible=states[p,d] if k=='AGAIN' else ''
        require(not accessible or accessible==actual,'shadow cannot create an initial right')
        lost=bool(actual and not accessible)
        denied=bool(r.accepted and not available)
        if k=='AGAIN' and lost:
            require(not strict_buy,'survived without first reservation')
        result.append(dict(part=part(d),kind=k,state=actual or '-',outcome=r.result,
            n=1,accepted=int(r.accepted),activated=int(r.activation=='CONFIRM'),
            wanted=int(x is not None),first_lost=int(lost),eligible=int(bool(accessible)),
            wanted_lost=int(x is not None and lost),strict=int(strict_buy),
            own_denial=int(x is not None and not strict_buy and not lost),
            need_full=int(r.full_short),full_deficit=r.full_need,
            reserve_denied=int(denied),reserve_deficit=float(1-prior) if denied else 0.,
            full_before=r.original_free,shadow_before=float(prior) if r.accepted else 0.,
            different=int(r.accepted and r.original_free!=float(prior)),
            retained_net=x.rezultat/17 if strict_buy else 0.))
    require(not shadow,'unseen cash record')
    labels=['part','kind','state','outcome']
    nums='n accepted activated wanted first_lost eligible wanted_lost strict own_denial need_full full_deficit reserve_denied reserve_deficit full_before shadow_before different retained_net'.split()
    data=pd.DataFrame(result,columns=labels+nums)
    require((data.wanted==data.wanted_lost+data.strict+data.own_denial).all(),'cash flow')
    return data.groupby(labels,as_index=False)[nums].sum()


def chronology(tables,role):
    bins=defaultdict(list)
    anchors=defaultdict(list)
    frame=tables['positions'].set_index(['ticker','vremya'])
    require(frame.index.is_unique,'price index')
    tick=pd.Timedelta(minutes=10)
    requests=tables['requests']
    swapped={(r.ticker,r.vhod) for r in tables['best5_selected'].itertuples()}
    recorded={(r.ticker,r.vhod):r for r in tables['trades'].itertuples()}
    for r in requests.itertuples():
        d=part(r.known.date().isoformat())
        t=0
        if not r.night:
            first=r.kind=='FIRST'
            t=int((r.known-r.known.normalize())//tick)-60-(0 if first else 11)
            require(t in SLOTS and r.target==r.known+(2 if first else 1)*tick,'lag control')
            due=(t+6 if first else 44)+60
            require(r.due==r.known.normalize()+due*tick,'due')
        price=early=net=None
        sale='NOT_FILLED'
        fee=removed=0.
        if pd.notna(r.entry):
            if not r.night:
                require(r.entry==r.target,'target change')
                key=r.ticker,(r.confirm if first else r.known)-tick
                price=log(frame.at[(r.ticker,r.entry),'open']/frame.at[key,'close'])
                early=log(frame.at[(r.ticker,r.entry),'open']/frame.at[(r.ticker,r.known-tick),'close'])
            trade=recorded.pop((r.ticker,r.entry))
            sale=category(r.due,r.exit)
            net=trade.rezultat
            removed=net if (r.ticker,r.entry) in swapped else 0.
            fee=trade.ves*.0005*(1+int(pd.notna(r.exit)))
            anchors[d,r.kind,r.state or '-',t,sale].append((r.known.date(),r.ticker,net,fee,removed))
        bins[d,r.known.year,r.kind,t,r.result,r.activation or '-',r.state or '-',sale,r.obstacles or '-'].append(
             (r.known.date(),r.ticker,price,early,r.accepted))
    require(not recorded,'omitted campaign')
    delays=[]
    for key,g in sorted(bins.items()):
        paid=[q[2] for q in g if q[2] is not None]
        initial=[q[3] for q in g if q[3] is not None]
        delays.append((*key,len(g),len({x[0] for x in g}),len({x[1] for x in g}),sum(x[4] for x in g),
                     len(paid),fsum(paid) if paid else None,fsum(initial) if initial else None))
    components=[]
    for key,g in sorted(anchors.items()):
        net,fee,removed=[fsum(v[i] for v in g)/17 for i in (2,3,4)]
        components.append((*key,len(g),len({x[0] for x in g}),len({x[1] for x in g}),net,
                           net+fee,fee,removed,net-removed))
    near(fsum(g[-5] for g in components),fsum(tables['trades'].rezultat)/17)
    near(fsum(g[-2] for g in components),fsum(tables['best5_selected'].rezultat)/17)
    return dict(delay=pd.DataFrame(delays,columns=('part year kind t reason activation state sale obstacles n dates tickers '
                         'accepted daylight logsum initial_logsum').split()),
                components=pd.DataFrame(components,columns=('part kind state t sale n dates tickers '
                         'net gross fee removed k').split()),
                reserve=cash_checks(tables,role))
