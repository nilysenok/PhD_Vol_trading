"""One reserve and early lot reduction before a scheduled closing transaction."""
from decimal import Decimal
import numpy as np
from k12dev import cap
from book import charge,cents,price
from .corridor import VARIABLE,coverage,choose,departure,install
from series08.split import FIELDS

KEYS='ABCTU'
FILES=('verify_capacity.py','test_capacity.py','../series08/split.py','../series08/horizon.py')
PAIRS=[(k,'T',0.) for k in 'ABC']
GROUPS=[tuple(KEYS)]


def target(p,key,i,j,k,t,cfg):
    last=51+cfg.delay
    if key=='A':
        times=[k+3,k+6,last-1,last]
        x=[cap(p,s,cfg.upper)[i,j] for s in times]
        if np.isfinite(x).all() and max(x)>x[-1]:
            return times[np.argmax(x)]-cfg.delay
    if key=='B':
        count=p.present[i-20:i,j,last-5:last+1].sum(0)
        return 51-int(np.argmax(count[::-1]))
    return 51


def portion(p,key,a,r,cfg,money,w):
    if not a['q']:
        return r.entry
    i,j=int(a['day'])+p.first,a['j']
    k,t,lot,q=map(int,(a['buy'],a['hit'],a['lot'],a['q']))
    partial=(q//lot//2)*lot
    due=k+6 if key=='U' else t+1+cfg.delay if key=='C' and 0<=t<50 else 0
    if due and partial:
        end=int(a['early_due'])
        assert k<due<end
        a['trim_due'],a['trim_target']=due,partial
        possible=np.flatnonzero(p.present[i,j,due:end])
        if not len(possible):
            a['trim_miss']=True
        else:
            sale=due+int(possible[0])
            x=p.open[i,j,sale]
            a['trim_open_day']=True
            a['trim_q'],a['trim_sell'],a['trim_price']=partial,sale,x
            a['trim_bars']=p.present[i,j,k:sale].sum()
            a['trim_credit'],a['trim_fee']=charge(partial,price(x,-cfg.bp))
            a['trim_pressure']=partial*100>p.volume[i,j,sale]*cfg.participation
    n=int(a['trim_q'])
    h,s=divmod(int(a['sell']),54)
    a['end_pressure']=(q-n)*100>p.volume[i+h,j,s]*cfg.participation
    a['over_out']=a['end_pressure'] or a['trim_pressure']
    debit,a['fee_buy']=charge(q,price(a['o'],cfg.bp))
    assert debit==a['debit']
    credit,a['fee_final']=charge(q-n,price(a['x'],-cfg.bp))
    a['fee']=a['fee_buy']+a['trim_fee']+a['fee_final']
    a['credit']=credit+a['trim_credit']
    a['net']=a['credit']-debit-a['fee']
    a['gross']=cents(Decimal(str(a['x']))*(q-n)+Decimal(str(a['trim_price']))*n-Decimal(str(a['o']))*q)
    if h:
        a['next_net']=credit-a['fee_final']-cents(Decimal(str(a['mark']))*(q-n))
        a['future_net'][0]=a['next_net']
    return r.entry


def rules(p):
    events=choose(p,dict(T=departure))['T']
    rules=install(p,dict.fromkeys(KEYS,events),target)
    p.extra_fields.extend([*FIELDS,('trim_target','i8'),('trim_open_day','?'),
                           ('trim_pressure','?'),('end_pressure','?')])
    p.secondary=portion
    return rules


def detail(p,b,arr,cfg):
    v={}
    for key,x in b.items():
        for f in ('day','j','buy','q','debit','fee_buy','o','guard','posted','hit'):
            assert np.array_equal(x[f],b['T'][f])
        y=b['T']
        clean=~(x['over_in']|x['over_out']|y['over_out'])
        move=(x['sell']!=y['sell'])|(x['trim_q']>0)
        flow=x['net']-y['net']
        v[key]=dict(pressure=x['trim_pressure'].sum()+x['end_pressure'].sum(),
                    changed=[[(m&move).sum(),flow[m].sum()/100,flow[m&clean].sum()/100]
                             for m in (x['day']<p.split,x['day']>=p.split)],
                    fees=[x[f].sum()/100 for f in ('fee_buy','trim_fee','fee_final')],
                    mixture=[s.sum()/100 for s in np.split(arr[key]['net']-arr['U']['net'],[p.split])],
                    orders=(x['trim_due']>0).sum(),miss=x['trim_miss'].sum())
    return v


def checks(k,s):
    t=s['base']['extra']
    return dict(mixture=min(t[k]['mixture'])>0,pressure=t[k]['pressure']<t['T']['pressure']
                and s['base']['arms'][k]['annual_pct']>=s['base']['arms']['T']['annual_pct'])


def power(k,s):
    return coverage(s,'TU') and min(a[0] for a in s['extra'][k]['changed'])>=10
