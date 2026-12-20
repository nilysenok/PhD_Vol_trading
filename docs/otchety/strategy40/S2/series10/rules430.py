"""One known event date, with ordinary days in the same interval coded as observed zeros."""
from calendar import monthrange
import numpy as np
from book import Scenario,Rule
from series04.longbook import block
from series06.rules267 import moves
from series07.orders import install,coverage,compare
from series07.at_open import mixed
from series07.rules333 import changes
from .rules418 import sums,removed
from .rules420 import PAIRS
from .registry import MAIN
from .screen import opportunity

from k12dev import NAMES,past
from rules68 import SECTORS
from .rules429 import obtain,calendar,fallback,BANDS

BOOKS='ABCTUVWLMNPQRFHJKGI'
GROUPS=[tuple(BOOKS)]
MATCH=False
SHIFT_X=True
CONTRASTS=tuple(('AT BT CT LT MT NT AU BV CW AP BQ CR UT VT WT PT QT RT AH CH HT FT '
                 'JT KT GT IT BJ CK CG CI AK AG AI').split())
MORE=tuple((a,'quote') for a in 'AT CT AH CH CK CG CI AK AG AI'.split())+(
    ('BT','term'),('BJ','term'),*((k+'T',f) for k in 'ABC' for f in ('split_net','risk')))
FAMILY=[[NAMES.index(symbol) for symbol in group.split()] for group in SECTORS]
SLOTS=np.array([23,26,29])
ENTRY='ACLNUWPRFHKGI'
FIXED=dict(H=23,F=23,K=26,G=29,I=32)


def fall(x):
    return np.round(x,10)<=-.0014


def source(p):
    z=moves(p,np.array([1]))[:,:,0]
    use=block(p,fall(z),1)
    o,x,s=[np.where(use,v,np.nan) for v in (p.open[:,:,1],z,.0014)]
    return Rule(o,x,s,use,use,np.full_like(x,np.inf),np.full_like(x,224),2,52,'multi')


def normalize(p,h):
    window=p.close[:,:,h:h+3]*p.volume[:,:,h:h+3]
    money=window.sum(2)
    money[~p.present[:,:,h:h+3].all(2)]=np.nan
    old=past(money,20,40)
    ratio=money/np.where(old>0,old,np.nan)
    count=np.zeros_like(old,int)
    normal=np.zeros_like(old,int)
    for ids in FAMILY:
        side=np.ones(old.shape[1],bool)
        side[ids]=False
        median=np.round(np.median(ratio[:,ids],axis=1),10)
        complete=np.isfinite(ratio[:,ids]).all(1)
        count[:,side]+=complete[:,None]
        normal[:,side]+=(complete&(median>=.5)&(median<=2.))[:,None]
    return (count>=2)&(normal*2>count)


def reaction(p):
    price=moves(p,SLOTS)
    completed=np.isfinite(price[:,:,0])
    count=completed.sum(1,keepdims=True)-completed
    losses=fall(price[:,:,0])
    n=losses.sum(1,keepdims=True)-losses
    idx=p.market[:,23:26,:]
    down=np.isfinite(idx[:,:,3]).all(1)&fall(np.log(idx[:,2,3]/idx[:,0,0]))
    p.drop=down[:,None]&(count>=8)&(2*n>count)
    p.ready={}
    for family,bits in [('A',fall(price)),('C',np.stack([normalize(p,h) for h in SLOTS],2))]:
        p.ready[family]=np.where(bits.any(2),SLOTS[bits.argmax(2)]+3,0)


def enabled(p,key,i):
    if key in 'UVWF':
        return True
    if key in 'PQR':
        return p.calendar[i].weekday()==4
    return key!='T' and p.band[int(key in 'LMN')][i] in BANDS[1:3]


def early(p,key,i,j,opening,q,cfg):
    assert q>0
    protect=key=='J' or (key in 'BMVQ' and p.drop[i,j])
    p.quick=26 if protect and enabled(p,key,i) else 45
    return True


def choices(p,src,keys):
    p.early,p.execute=early,fallback
    times={key:np.full(src.signal.shape,4) for key in keys}
    filters={key:src.signal.copy() for key in keys}
    for key in set(keys)&set(ENTRY):
        active=np.fromiter((enabled(p,key,i) for i in range(len(src.signal))),bool)
        if key in FIXED:
            times[key][active]=FIXED[key]
            continue
        slot=p.ready['A' if key in 'ALUP' else 'C'][active]
        times[key][active]=np.where(slot>0,slot,32)
        filters[key][active]&=slot>0
    return install(p,src,times,filters)


def rules(p):
    reaction(p)
    return choices(p,source(p),BOOKS)


def features(p,i,j,src):
    moves=np.log(p.close[i,:,22]/p.open[i,:,22])
    other=np.isfinite(moves)
    other[j]=False
    fields=(np.log(p.close[i,j,22]/p.close[i,j,3]),moves[j],
            np.log(p.market[i,22,3]/p.market[i,22,0]),np.median(moves[other]) if other.any() else np.nan)
    d=p.calendar[i].date()
    return (src.shock[i,j],*(v if np.isfinite(v) else 0. for v in fields),
            *(float(not np.isfinite(v)) for v in fields),
            *(float(d.weekday()==w) for w in range(5)),float(d.day),float(d.month),
            float(monthrange(d.year,d.month)[1]-d.day<3))


def prepare(p):
    src=source(p)
    b=mixed(p,choices(p,src,'F'),Scenario(),[('F',)])['F']
    out={0:[],1:[]}
    for row in b:
        i,j=p.first+int(row['day']),int(row['j'])
        x=features(p,i,j,src)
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
                 crossing=total(bought&(x['early_due']<45)&(x['sell']>x['early_due'])),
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
        v['held_dates']=distinct(assigned&bought)
        v['reached']=distinct(assigned)
        v['event_days']=[np.isin(a,BANDS[1:3]).sum() for a in np.split(p.band[0][p.first:],[p.split])]
        if k!='B':
            ready=p.ready[k][i,j]
            v['triggers']=[total(assigned&(ready==t)) for t in (0,26,29,32)]
            v['unavailable']=total(assigned&(ready>0)&(x['status']=='filter'))
            v['rejected']=total(assigned&(ready>0)&(x['status']!='filter')&~bought)
            for h,key in zip((26,29,32),'KGI'):
                mask=assigned&(ready==h)
                assert np.array_equal(x[mask],b[key][mask])
        else:
            mask=assigned&p.drop[i,j]
            assert np.array_equal(x[mask],b['J'][mask])
        v['own_available']=total(x['net']*assigned)/100
        v['risk']=total(assigned*(x['net'].clip(max=0)-y['net'].clip(max=0)))/100
        pre=assigned&bought&(x['sell']<45)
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
        t=v['vs_'+d]=(compare if a in ENTRY else changes)(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=t['scaled']
    return extra




def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and min(t['ordinary'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10 and
            (k=='B' or min(t['held_dates'])>=10))


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='UP',B='VQ',C='WR')[k]),
                own=min(t['own_available'])>0,friday=min(t['split_net'])>0,
                risk=min(t['risk'])>0,
                fixed=all(min(t['vs_'+h]['daily'])>0 for h in ('J' if k=='B' else 'HKGI')),
                after=k=='B' or min(t['vs_H']['quote'])>0,
                timing=min(t['vs_T']['quote' if k!='B' else 'term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))
