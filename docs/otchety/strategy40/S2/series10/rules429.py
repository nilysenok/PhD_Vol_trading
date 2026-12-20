"""One known event date, with ordinary days in the same interval coded as observed zeros."""
from calendar import monthrange
import numpy as np
from book import Scenario,Rule
from series04.longbook import block
from series06.rules267 import moves,history
from series07.orders import install,coverage,compare
from series07.at_open import mixed
from series07.rules333 import changes
from .rules418 import sums,removed
from .rules420 import PAIRS
from .registry import MAIN
from .screen import opportunity

BOOKS='ABCTUVWLMNPQR'
GROUPS=[tuple(BOOKS)]
MATCH=False
SHIFT_X=True
CONTRASTS=tuple('AT BT CT LT MT NT AU BV CW AP BQ CR UT VT WT PT QT RT'.split())
MORE=(('AT','term'),('BT','term'),('CT','quote'),*((k+'T',f) for k in 'ABC'
      for f in ('split_net','risk')),( 'AT','before'),('BT','before'))
BANDS=('unknown','meeting_fri','meeting_else','friday','ordinary')
SLOTS=np.array([1,4,7,10])


def calendar(calendar,view,lag):
    current={}
    labels=[]
    for i,day in enumerate(calendar):
        options={}
        if i>=lag and calendar[i-lag].year>=2015:
            at=calendar[i-lag]
            for stamp,target in view(at):
                assert stamp<at<=day and target>stamp
                if target>=day:
                    assert stamp not in options or target==options[stamp]
                    options[stamp]=target
        if not options:
            labels.append('unknown')
            continue
        newest=max(options)
        current[day]=newest.toordinal()
        labels.append(('meeting_fri' if day.weekday()==4 else 'meeting_else') if options[newest]==day
                      else ('friday' if day.weekday()==4 else 'ordinary'))
    return np.array(labels),current


def obtain(p,view):
    p.band={}
    p.notice={}
    for lag in (0,1):
        p.band[lag],p.notice[lag]=calendar(p.calendar.date,view,lag)


def source(p):
    z=moves(p,SLOTS)
    m,s=history(z)
    valid=(z<0)&(s>0)&(z<m-3*s)
    signal=block(p,valid.any(2),1)
    i,j=np.where(signal)
    idx=valid.argmax(2)[signal]
    h=SLOTS[idx]
    slots=np.full(signal.shape,2)
    slots[i,j]=h+3
    ref,loss,scale=[np.full(signal.shape,np.nan) for _ in range(3)]
    ref[i,j]=p.open[i,j,h]
    loss[i,j]=z[i,j,idx]
    scale[i,j]=s[i,j,idx]
    return Rule(ref,loss,scale,signal,signal,np.full_like(loss,np.inf),np.full_like(loss,224),2,52,'multi'),slots


def enabled(p,key,i):
    if key in 'UVW':
        return True
    if key in 'PQR':
        return p.calendar[i].weekday()==4
    return key!='T' and p.band[int(key in 'LMN')][i] in BANDS[1:3]


def early(p,key,i,j,opening,q,cfg):
    assert q>0
    use=enabled(p,key,i)
    stop=key in 'ALUP' or (key in 'BMVQ' and p.close[i,j,20]>=p.goal[i,j])
    p.quick=21 if use and stop else 45
    return True


def fallback(p,key,i,j,opening,q,paid,cfg,limit):
    assert limit==224
    return 62


def choices(p,src,h,keys):
    p.early,p.execute,p.goal=early,fallback,src.reference
    times={k:h.copy() for k in keys}
    for key in set(keys)&set('CNWR'):
        active=np.fromiter((enabled(p,key,i) for i in range(len(h))),bool)
        times[key][active]=23
    return install(p,src,times)


def rules(p):
    return choices(p,*source(p),BOOKS)


def features(p,i,j,h,src):
    t=h-3
    v=np.log(p.close[i,:,h-1]/p.open[i,:,t])
    good=np.isfinite(v)&p.present[i,:,t:h].all(1)
    good[j]=False
    m=np.log(p.market[i,h-1,3]/p.market[i,t,0])
    d=p.calendar[i].date()
    return (src.shock[i,j],src.scale[i,j],h,m if np.isfinite(m) else 0.,float(not np.isfinite(m)),
            np.median(v[good]) if good.any() else 0.,float(not good.any()),
            *(float(d.weekday()==w) for w in range(5)),float(d.day),float(d.month),
            float(monthrange(d.year,d.month)[1]-d.day<3))


def prepare(p):
    src,h=source(p)
    b=mixed(p,choices(p,src,h,'T'),Scenario(),[('T',)])['T']
    out={0:[],1:[]}
    for row in b:
        i,j=p.first+int(row['day']),int(row['j'])
        x=features(p,i,j,int(h[i,j]),src)
        for lag in out:
            label=p.band[lag][i]
            out[lag].append(opportunity(p,row,(*x,float(label!='unknown')),(float(label in BANDS[1:3]),)))
    return b,out


def detail(p,b,arr,cfg):
    extra={}
    y=b['T']
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        bought=x['q']>0
        parts=(x['day']<p.split,x['day']>=p.split)
        def total(values):
            return np.array([values[t].sum() for t in parts])
        i,j=x['day']+p.first,x['j']
        v.update(early=total(bought&(x['early_due']<45)),missed=total(x['early_miss']),
                 crossing=total(bought&(x['early_due']<45)&(x['sell']>=22)),
                 delayed=total(bought&(x['buy']>=23)))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        band=p.band[lag][i]
        assigned=np.isin(band,BANDS[1:3])
        assert np.array_equal(x[~assigned],y[~assigned])
        active=assigned&(y['q']>0)
        both=(y['q']>0)&bought
        changed=assigned&(bought|(y['q']>0))&(~both|(x['sell']!=y['sell'])|(x['buy']!=y['buy']))
        def distinct(mask):
            return [len(np.unique(i[mask&t])) for t in parts]
        v['updates']=distinct(active)
        v['switches']=distinct(changed)
        v['ordinary']=distinct((band=='friday')&(y['q']>0))
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=total(z),eligible=total(z&(y['q']>0)),net=total(z*y['net'])/100,
                      own=total(z*x['net'])/100,filled=total(z&bought),changed=total(z&changed))
        if k not in 'ABC':
            continue
        v['valid_count']=total(bought&assigned)
        v['own_available']=total(x['net']*assigned)/100
        v['risk']=total(assigned*(x['net'].clip(max=0)-y['net'].clip(max=0)))/100
        pre=assigned&bought&(x['sell']<22)
        v['before_count']=total(pre)
        v['before']=total(pre*x['net'])/100
        ref=b[dict(A='U',B='V',C='W')[k]]
        v['friday']={}
        for name in ('meeting_fri','friday'):
            rates=[(g==name).sum() for g in np.split(p.band[0][p.first:],[p.split])]
            money=total((band==name)*(ref['net']-y['net']))/100
            v['friday'][name]=dict(days=rates,amount=money)
        f,g=v['friday'].values()
        v['split_count']=[min(r,s) for r,s in zip(f['days'],g['days'])]
        v['split_net']=[a/max(1,r)-b0/max(1,s) for a,b0,r,s in zip(f['amount'],g['amount'],f['days'],g['days'])]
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
        t=v['vs_'+d]=(compare if a in 'CNWR' else changes)(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=t['scaled']
    return extra




def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and min(t['ordinary'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='UP',B='VQ',C='WR')[k]),
                own=min(t['own_available'])>0,friday=min(t['split_net'])>0,
                risk=min(t['risk'])>0,early=k=='C' or min(t['before'])>0,
                timing=min(t['vs_T']['quote' if k=='C' else 'term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))
