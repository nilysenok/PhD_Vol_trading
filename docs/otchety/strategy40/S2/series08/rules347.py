"""One fixed slot per day. Distinguish the extension from ordinary long exposure."""
import numpy as np
from k12dev import past
from book import Rule
from series04.longbook import block
from series04.rules180 import scale,normalized
from series07.orders import VARIABLE,submit,coverage
from series07.late import fall
from series07.rules311 import pairs

FILES=('../series07/late.py','../series07/verify_late.py','../series07/evening.py',
       '../series07/verify_evening.py','../series07/rules315.py','../series05/rules230.py')
GROUPS=[tuple(g) for g in ('AT','BU','CV','X','R','Z','WM','YJ','H','I','K')]
PAIRS=list(zip('ABC','TUV',[0.]*3))


def regular(p):
    d,j=np.indices(p.open.shape[:2])
    return (d-p.first+7*j)%36==0


def rules(p):
    p.extra_fields=[('posted','i8'),('guard','f8'),('release','i4')]
    p.market_only,p.submit,p.entries=True,submit,{}
    out={}
    def add(k,raw,h):
        e=block(p,raw,4 if k in 'XRZ' else 8)
        p.entries[k]=np.where(e,h,2)
        ref=p.open[:,:,h-3]
        end=p.close[:,:,h-1]
        z=np.log(end/ref)
        z[~p.present[:,:,h-3:h].all(2)]=np.nan
        blank=np.full_like(z,np.nan)
        fields=[np.where(e,a,np.nan) for a in (ref,z,past(z,60,120,True))] if k in 'ABCTUVXRZ' else [blank]*3
        out[k]=Rule(*fields,e,e&np.isfinite(end),np.full_like(z,np.inf),
                    np.full_like(z,224 if k in 'TUVXRZMJ' else 440),2,52,'multi')
    w=regular(p)
    full=p.present[:,:,1:43].all(2)
    trend=p.close[:,:,42]-p.open[:,:,1]
    for h,keys,condition in [(25,'ATXH',True),(46,'BURI',full&(trend>0)),(46,'CVZK',full&(trend<0))]:
        shock=fall(p,h-3,h)&condition
        for k in keys[:-1]:
            add(k,shock,h)
        add(keys[-1],w&condition&p.present[:,:,h-3:h].all(2)&(p.close[:,:,h-1]>=p.open[:,:,h-3]),h)
    for k in 'WMYJ':
        add(k,w,25 if k in 'WM' else 46)
    def prepare(p,k,row,cfg,past):
        row['release']=row['day']+(4 if k in 'XRZ' else 8)
    p.prepare=prepare
    return out


def extension(p,x,y):
    mask=x['q']>0
    a,b=x[mask],y[mask]
    i=a['day']+p.first
    def exit_price(v):
        return p.market[i+v['sell']//54,v['sell']%54,0]
    movement=(exit_price(a)-exit_price(b))/p.market[i,a['buy'],0]
    credit=a['net']-b['net']-movement*a['debit']
    valid=[np.isfinite(credit)&u for u in (a['day']<p.split,a['day']>=p.split)]
    return np.array([[credit[m].sum()/100,a['debit'][m].sum()/100] for m in valid]),[m.sum() for m in valid]


def omitted(p,x,y):
    kept=set(zip(x['day'],x['j']))
    z=[r for r in y if r['q'] and (r['day'],r['j']) not in kept]
    return [[len(a),sum(r['net'] for r in a)/100] for a in
            ([r for r in z if r['day']<p.split],[r for r in z if r['day']>=p.split])]


def detail(p,b,arr,cfg):
    extra={}
    for k,d in zip('ABCWY','TUVMJ'):
        t=extra[k]=pairs(p,b[k],b[d])
        t['step'],t['step_n']=extension(p,b[k],b[d])
    for k,f,w,h in zip('ABC','XRZ','WYY','HIK'):
        x=b[k]
        extra[k].update(ordinary=normalized(scale(p,x),scale(p,b[w])),
                        opposite=normalized(scale(p,x),scale(p,b[h])),
                        relative_step=normalized(extra[k]['step'],extra[w]['step']),
                        frequent=[u.sum()/100 for u in np.split(arr[k]['net']-arr[f]['net'],[p.split])],
                        skipped=omitted(p,x,b[f]),added=omitted(p,b[f],x))
    return extra


def power(k,s):
    controls=dict(A='TXWMH',B='URYJI',C='VZYJK')[k]
    def enough(t):
        v=s['extra'][t]
        return min(v['changes'])>=10 and min(v['step_n'])>=20 and sum(v['step_n'])>=.95*v['count']
    return coverage(s,controls) and enough(k) and enough(controls[2])


def checks(k,s):
    v=s['base']['extra'][k]
    return {f:min(v[f])>0 for f in ('ordinary','opposite','relative_step','frequent')}
