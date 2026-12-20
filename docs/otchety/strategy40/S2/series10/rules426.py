"""All decisions concern the retained quantity of an actual purchase."""
from datetime import datetime,time,timedelta
from math import log
import numpy as np
from k12dev import NAMES,GRID
from book import Scenario,price,charge
from series07.orders import coverage
from series07.at_open import mixed
from series04.rules180 import normalized
from .halfway import setup
from .rules418 import sums,removed
from .screen import CLOCK,Opportunity
from .registry import MAIN
from .metal import obtain,fields

BOOKS='ABCTUVWXLMNPQR'
BANDS=('refused','no_hit','no_size','no_update','no_fit','positive','zero','negative')
SHIFT_X=True
CONTRASTS=tuple('AT BT CT LT MT NT AX BX CX AU BU CU AP BQ CR AW BW CV'.split())
MORE=tuple((k+'T','term') for k in 'ABC')
MATCH=False
GROUPS=[tuple(BOOKS)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def rules(p):
    return setup(p,BOOKS)


def prepare(p):
    orders=setup(p,'X')
    src=orders['X']
    book=mixed(p,orders,Scenario(),[('X',)])['X']
    panels={0:[],1:[]}
    for r in book:
        if not r['hit_day']:
            continue
        d,j,k,h=(int(r[key]) for key in ('day','j','buy','hit_day'))
        i=p.first+d
        u=i+h
        q=int(r['q'])
        lot=int(r['lot'])
        n=q//(2*lot)*lot
        def stamp(day,slot):
            start=datetime.combine(p.days[d+day].date(),time.min,tzinfo=CLOCK)
            return start+timedelta(minutes=int(GRID[slot]))
        current=stamp(h,46)
        one=timedelta(microseconds=1)
        end=stamp(*divmod(int(r['sell']),54))
        m=log(p.market[u,45,3]/p.market[i,k,0])
        x=(src.shock[i,j],src.scale[i,j],k,h,log(r['o']/p.goal[i,j]),log(p.close[u,j,45]/r['o']),
           (q-n)/q,float(n>0),m if np.isfinite(m) else 0.,float(not np.isfinite(m)))
        when=np.flatnonzero(p.present[u,j,46:53])
        value=0.
        first=last=None
        if n and len(when):
            slot=46+int(when[0])
            first=stamp(h,slot)+2*one
            last=end
            def net(q,x):
                cash,fee=charge(q,price(x,-2))
                return cash-fee
            early=p.open[u,j,slot]
            value=10000.*(net(n,early)+net(q-n,r['x'])-net(q,early))/int(r['debit'])
            r['screen_sale']=h*54+slot
        r['screen_value']=value
        for lag in panels:
            a,z,_=fields(p,u,j,lag)
            more=(float(p.metal[lag][5][u].mean()),z[-1]) if a[-1] else (0.,0.)
            panels[lag].append(Opportunity(NAMES[j],(*x,*a),more,current,current.replace(hour=0,minute=0),
                                 current,current+one,first,last,end+timedelta(minutes=10),value,0.,0.))
    return book,panels


def scale(p,x):
    r=x[x['q']>0]
    i,j=r['day']+p.first,r['j']
    finish=p.market[i+r['sell']//54,r['sell']%54,0]
    mask=r['trim_q']>0
    early=p.market[i+r['trim_sell']//54,r['trim_sell']%54,0]
    finish[mask]+=(early[mask]-finish[mask])*r['trim_q'][mask]/r['q'][mask]
    excess=r['net']-(finish/p.market[i,r['buy'],0]-1)*r['debit']
    return np.array([[(excess[u]).sum()/100,r['debit'][u].sum()/100]
                     for mask in (r['day']<p.split,r['day']>=p.split)
                     for u in [np.isfinite(excess)&mask]])


def detail(p,b,arr,cfg):
    extra={}
    ref=b['T']
    i,j=ref['day']+p.first,ref['j']
    parts=(ref['day']<p.split,ref['day']>=p.split)
    def total(values):
        return np.array([values[t].sum() for t in parts])
    scales={k:scale(p,x) for k,x in b.items()}
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        assert all(np.array_equal(x[z],ref[z]) for z in ('day','j','buy','q','o','guard','posted','debit','hit_day'))
        if k not in 'XU':
            assert all(np.array_equal(x[z],ref[z]) for z in ('trim_q','trim_sell','trim_fee','trim_credit'))
        held=x['q']>0
        hit=x['hit_day']>0
        part=x['trim_q']>0
        due=(x['due']==224)
        v.update(hit=total(hit),retained=total(part),short=total(part&~due),lost=total(x['trim_miss']),
                 fees=[x[f].sum()/100 for f in ('fee_buy','trim_fee','fee_final')],
                 unreached=total(held&~hit),without=total((~hit)*x['net'])/100,
                 crossed=total(hit&((x['day']+x['hit_day'])>=p.split)&(x['day']<p.split)),
                 changed_year=total(hit&(p.days[x['day']].year!=p.days[x['day']+x['hit_day']].year)))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        band=np.full(len(x),'refused',dtype='U12')
        band[held]='no_hit'
        band[hit]='no_size'
        for t in np.flatnonzero(part):
            state=fields(p,i[t]+x['hit_day'][t],j[t],lag)[2]
            band[t]='no_fit' if state in ('no_beta','no_partial') else state
        later=k in 'BCMN'
        assigned=x['fact']>0
        if later:
            v['no_later']=total(assigned&(x['next_fact']==0))
            v['no_later_net']=total(assigned*(x['next_fact']==0)*x['net'])/100
            assigned&=x['next_fact']>0
        src=x['next_fact'] if later else x['fact']
        changed=x['sell']!=ref['sell']
        assert not (changed&~assigned).any()
        assert np.array_equal(x['net'][~assigned],ref['net'][~assigned])
        def distinct(mask):
            return [len(np.unique(src[mask&t])) for t in parts]
        v['updates']=distinct(assigned)
        v['switches']=distinct(changed)
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=total(z),eligible=total(z&held),net=total(z*ref['net'])/100,
                      own=total(z*x['net'])/100,filled=total(z&held),changed=total(z&changed))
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
        t=v['vs_'+d]=dict(daily=sums(arr[a]['net']-arr[d]['net'],p.split))
        if d=='T':
            t['term']=total(b[a]['net']-ref['net'])/100
            v['comparison']=t['scaled']=normalized(scales[a],scales[d])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='XUPW',B='XUQW',C='XURV')[k]),
                own=min(t['own_available'])>0,term=min(t['vs_T']['term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)
