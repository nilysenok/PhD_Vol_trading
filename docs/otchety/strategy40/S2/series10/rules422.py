"""Sell positions still below their original price only on news after purchase."""
from dataclasses import replace
from datetime import datetime,time,timedelta
from math import log
import numpy as np
from k12dev import NAMES,GRID
from book import Scenario,price,charge
from series04.longbook import block
from series07.orders import install,source,coverage
from series07.at_open import mixed
from series07.rules333 import changes
from .fx import obtain as baseline,FIRST
from .screen import Opportunity,CLOCK
from .registry import MAIN
from .rules418 import removed,sums

BOOKS='ABCTUVWLMN'
BANDS=('refused','hit','no_update','no_beta','positive','zero','negative')
SHIFT_X=False
CONTRASTS=('AT','BT','CT','LT','MT','NT','AU','AV','BV','BW','CV','CW')
MORE=tuple((k+'T','term') for k in 'ABC')
MATCH=False
GROUPS=[tuple(BOOKS)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def obtain(p,view):
    baseline(p,view)
    p.previous={}
    for lag in (0,1):
        ids=p.previous[lag]=np.zeros(len(p.calendar),int)
        for i in range(lag,len(ids)):
            day=p.calendar[i-lag].date()
            before=view(day) if day>=FIRST else ()
            if before:
                ids[i]=before[-1][0].toordinal()


def queue(p):
    original,h=source(p)
    active=block(p,original.signal,8)
    def mask(value):
        return np.where(active,value,np.nan)
    src=replace(original,signal=active,accept=active,anchor=np.full_like(original.anchor,440),
                shock=mask(original.shock),reference=mask(original.reference),scale=mask(original.scale))
    p.goal=src.reference
    return src,h


def update(p,i,j,lag,a):
    assert 1<=a<=4
    ids,age,f,beta=p.fx[lag]
    t=i+a
    if not p.previous[lag][i] or not np.isfinite(beta[i,j]) or ids[t]<=p.previous[lag][i]:
        return (0.,)*5
    return (1.,f[t],beta[i,j],f[t]*beta[i,j],float(age[t]))


def select(p,key,i,j):
    lag=int(key in 'LMN')
    name=dict(L='A',M='B',N='C').get(key,key)
    stop=dict(U=1,V=4,W=4).get(name,8)
    first,adverse,last=0,0,0
    side=None
    for a in range(1,stop+1):
        if name in 'UW':
            continue
        close=p.close[i+a,j,1]
        if not np.isfinite(close):
            continue
        if close>=p.goal[i,j]:
            return a,first,0,True
        if a>4:
            continue
        z=update(p,i,j,lag,a)
        if z[0]:
            first=first or a
            last=a
            side=round(float(z[3]),10)
            if side<0:
                adverse=adverse or a
                if name=='A':
                    return a,first,a,False
        if a==4 and name=='B' and adverse:
            return a,first,adverse,False
        if a==4 and name=='C' and last and not (adverse and side>0):
            return a,first,last,False
    return stop,first,0,False


def execute(p,key,i,j,o,q,cost,cfg,limit):
    assert limit==440
    return 54*select(p,key,i,j)[0]+8


def setup(p,keys):
    src,h=queue(p)
    p.execute=execute
    r=install(p,src,dict.fromkeys(keys,h))
    p.extra_fields.extend([('release','i4'),('fact','i4'),('cause','i4'),('hit','?')])
    return r


def rules(p):
    return setup(p,BOOKS)


def trade(p,rules,cfg,groups):
    b=mixed(p,rules,cfg,groups)
    for k,book in b.items():
        book['release']=book['day']+8
        for r in book:
            if not r['q']:
                continue
            i,j=p.first+int(r['day']),int(r['j'])
            period,first,reason,hit=select(p,k,i,j)
            ids=p.fx[int(k in 'LMN')][0]
            r['fact']=ids[i+first] if first else 0
            r['cause']=ids[i+reason] if reason else 0
            r['hit']=hit
            assert period==r['sell']//54
    return b


def terms(p,r):
    i,j=p.first+int(r['day']),int(r['j'])
    mark=p.close[i+1,j,1]
    return bool(r['q'] and np.isfinite(mark) and mark<p.goal[i,j])


def opportunity(p,r,x,z):
    d,j=int(r['day']),int(r['j'])
    i=d+p.first
    def mark(day,h):
        return datetime.combine(p.days[day].date(),time.min,tzinfo=CLOCK)+timedelta(minutes=int(GRID[h]))
    early=8+int(np.flatnonzero(p.present[i+1,j,8:53])[0])
    now=mark(d+1,2)
    micro=timedelta(microseconds=1)
    sale=mark(d+int(r['sell'])//54,int(r['sell'])%54)
    a,fee=charge(int(r['q']),price(p.open[i+1,j,early],-2))
    t,fee_t=charge(int(r['q']),price(r['x'],-2))
    delta=10000.*int(t-fee_t-a+fee)/int(r['debit'])
    return Opportunity(NAMES[j],x,z,now,mark(d+1,0)-timedelta(minutes=int(GRID[0])),
                       now,now+micro,mark(d+1,early),sale,sale+timedelta(minutes=10),delta,0.,0.)


def prepare(p):
    control=setup(p,'T')
    book=trade(p,control,Scenario(),[('T',)])['T']
    src=control['T']
    rows={0:[],1:[]}
    for r in book:
        if not terms(p,r):
            continue
        d,j,h=int(r['day']),int(r['j']),int(r['buy'])
        i=d+p.first
        goal=p.goal[i,j]
        price1=p.close[i+1,j,1]
        m=np.log(p.market[i+1,1,3]/p.market[i,h,0])
        x=(src.shock[i,j],src.scale[i,j],float(h),log(r['o']/goal),log(price1/goal),
           log(price1/r['o']),m if np.isfinite(m) else 0.,float(not np.isfinite(m)))
        for lag in rows:
            rows[lag].append(opportunity(p,r,x,update(p,i,j,lag,1)))
    return book,rows


def detail(p,b,arr,cfg):
    extra={}
    y=b['T']
    i,j=y['day']+p.first,y['j']
    first_morning=p.close[i+1,j,1]
    bought=y['q']>0
    complete=np.isfinite(np.stack([p.close[i+t,j,1] for t in range(1,9)])).all(0)
    initial=bought&np.isfinite(first_morning)&(first_morning<p.goal[i,j])
    delay_u=(b['U']['sell']>62)
    delay_t=(y['sell']>y['due'])
    parts=(y['day']<p.split,y['day']>=p.split)
    def total(values):
        return np.array([values[t].sum() for t in parts])
    for k,x in b.items():
        for col in ('day','j','buy','q','o','guard','posted','debit','release'):
            assert np.array_equal(x[col],y[col])
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        if k=='T':
            years=p.days.year.to_numpy()
            v['next_year']=total(initial&(years[y['day']]!=years[y['day']+1]))
            v['next_half']=total(initial&(y['day']+1==p.split))
            v['morning']=total(initial)
            v['missing_c1']=total(bought&~np.isfinite(first_morning))
            v['delays']=[total(initial&(delay_u==a)&(delay_t==c)) for a in (False,True) for c in (False,True)]
        v['paths']={}
        for name,group in [('hit',y['hit']),('missing',~y['hit']&~complete),('never',~y['hit']&complete)]:
            group=group&bought
            v['paths'][name]=dict(n=total(group),net=total(group*x['net'])/100,
                   loss=total(group*(-x['net']).clip(min=0))/100,
                   changes=total(group&(x['sell']!=y['sell'])))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        band=np.full(len(y),'refused',dtype='U10')
        for idx in np.flatnonzero(bought):
            d,h=i[idx],j[idx]
            if not x['fact'][idx]:
                band[idx]=('hit' if y['hit'][idx] and y['sell'][idx]//54<=4 else
                           'no_beta' if not p.previous[lag][d] or not np.isfinite(p.fx[lag][3][d,h])
                           else 'no_update')
            else:
                ids=p.fx[lag][0]
                a=int(np.flatnonzero(ids[d:d+5]==x['fact'][idx])[0])
                g=round(float(update(p,d,h,lag,a)[3]),10)
                band[idx]='negative' if g<0 else 'positive' if g>0 else 'zero'
        assigned=x['fact']>0
        changed=x['sell']!=y['sell']
        assert np.array_equal(changed,x['cause']>0) and (assigned>=changed).all()
        def distinct(col):
            return [len(np.unique(x[col][t&(x[col]>0)])) for t in parts]
        v['updates']=distinct('fact')
        v['switches']=distinct('cause')
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=total(z),eligible=total(z&bought),net=total(z*y['net'])/100,
                      own=total(z*x['net'])/100,filled=total(z&bought),changed=total(z&changed))
        v['valid_count']=total(assigned)
        v['own_available']=total(assigned*x['net'])/100
        if k not in 'ABC':
            continue
        v['exposure']=[]
        for section in (slice(None,p.split),slice(p.split,None)):
            left,right=[arr[key]['exp'][section].sum() for key in (k,'T')]
            nx,ny=[arr[key]['net'][section].sum()/100 for key in (k,'T')]
            v['exposure'].append(min(left,right)*(nx/left-ny/right) if min(left,right)>0 else None)
        left,right=arr[k]['net'],arr['T']['net']
        v.update(minus3=removed(left,p.split),minus3delta=removed(left-right,p.split),
                 joint_loss=sums(np.minimum((-left).clip(min=0),(-right).clip(min=0)),p.split),
                 loss=sums((-left).clip(min=0),p.split),
                 active_both=(arr[k]['active']&arr['T']['active']).sum(),screen_ok=p.screen_ok)
    for a,d in CONTRASTS:
        v=extra[a]
        t=v['vs_'+d]=changes(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=t['scaled']
    return extra


def checks(k,s):
    e=s['base']['extra']
    t=e[k]
    delayed=e[dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in ('UV' if k=='A' else 'VW')),
                own=min(t['own_available'])>0,term=min(t['vs_T']['term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                failure=(not any(t['paths']['missing']['n']) and
                         all(a<b for a,b in zip(t['paths']['never']['loss'],e['T']['paths']['never']['loss']))),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)
