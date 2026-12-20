"""One adverse move before the announced close, at most one decision per name."""
from calendar import monthrange
from datetime import datetime,time,timedelta
from zoneinfo import ZoneInfo
from decimal import Decimal
import numpy as np
from k12dev import NAMES
from book import Rule,Scenario,cents
from series06.rules267 import moves
from series07.orders import coverage
from series07.rules333 import changes
from series07.across import move,ordered,compare,crosses
from series07.at_open import mixed
from series04.rules180 import scale,normalized
from .rules429 import calendar
from .rules430 import FAMILY,fall
from .rules418 import sums,removed
from .registry import MAIN
from .screen import opportunity

BOOKS='ABCTUVWLMNPQRHF'
GROUPS=[tuple(BOOKS)]
MATCH=False
SHIFT_X=True
PAIRS=[(k,'T',0.) for k in 'ABC']
CONTRASTS=tuple('AT BT CT LT MT NT AU BV CW AP BQ CR UT VT WT PT QT RT HT FT CH BA'.split())
MORE=tuple((a,'term') for a in ('AT','BT','BA'))+(('CT','quote'),('CH','quote'),
      *((k+'T',f) for k in 'ABC' for f in ('split_net','risk','gap_loss','gap_diff')),
      ('AT','before'),('BT','before'))
BANDS=('unknown','end21','end22','weekday','other')
SHIFT='CNWRHF'


def announced(days,view,lag):
    labels=[]
    release={}
    for i,d in enumerate(days):
        valid={}
        if i>=lag and days[i-lag].year>=2015:
            at=days[i-lag]
            for a,l,r in view(at):
                assert a+timedelta(days=2)<=at and a<l<r and (r-l).days==1
                if r.year==d.year:
                    assert r not in valid
                    valid[r]=a
        if not valid:
            labels.append('unknown')
            continue
        assert len(valid)==8 and len(set(valid.values()))==1
        release[d]=next(iter(valid.values())).toordinal()
        if d in valid:
            h=datetime.combine(d,time(14),ZoneInfo('America/New_York')).astimezone(ZoneInfo('Europe/Moscow'))
            assert h.date()==d and h.hour in (21,22)
            labels.append('end'+str(h.hour))
        else:
            labels.append('weekday' if d.weekday() in (2,3) else 'other')
    return np.asarray(labels),release


def obtain(p,views):
    assert set(views)=={'fomc','cbr'}
    p.band,p.notice,p.cbr={},{},{}
    for lag in (0,1):
        p.band[lag],p.notice[lag]=announced(p.calendar.date,views['fomc'],lag)
        p.cbr[lag]=calendar(p.calendar.date,views['cbr'],lag)[0]


def source(p):
    z=moves(p,np.array([42]))[:,:,0]
    pick=np.zeros_like(z,bool)
    scores=np.where(fall(z),np.round(z,10),np.inf)
    for i in range(p.first,len(z)-1):
        scores[i,pick[i-1]]=np.inf
        j=np.argmin(scores[i])
        if np.isfinite(scores[i,j]):
            pick[i,j]=True
    a,b,c=[np.where(pick,t,np.nan) for t in (p.open[:,:,42],z,.0014)]
    return Rule(a,b,c,pick,pick,np.full_like(z,np.inf),np.full_like(z,224),2,52,'multi')


def broad(p):
    w=moves(p,np.array([48]))[:,:,0]
    count=np.zeros_like(w,int)
    for ids in FAMILY:
        side=np.ones(w.shape[1],bool)
        side[ids]=False
        count[:,side]+=fall(np.median(w[:,ids],axis=1))[:,None]
    return count>=2


def enabled(p,key,i):
    if key in 'UVWF':
        return True
    if key in 'PQR':
        return p.calendar[i].weekday() in (2,3)
    return key!='T' and p.band[int(key in 'LMN')][i] in BANDS[1:3]


def early(p,key,i,j,opening,q,cfg):
    if p.entries[key][i,j]==4:
        p.quick=8
        return True
    p.quick=51
    return enabled(p,key,i) and (key in 'ALUP' or (key in 'BMVQ' and p.drop[i,j]))


def normal(p,key,i,j,opening,q,paid,cfg,limit):
    assert limit==224
    return 62+cfg.delay


def choices(p,src,keys):
    p.early,p.execute=early,normal
    h,shift,permit={},{},{}
    if set(keys)&set(SHIFT):
        fresh=fall(moves(p,np.array([1]))[:,:,0])
    for key in keys:
        late=shift[key]=np.zeros(src.signal.shape,bool)
        h[key]=np.full(src.signal.shape,45)
        allow=permit[key]=src.signal.copy()
        if key in SHIFT:
            for i,j in zip(*np.where(src.signal)):
                if enabled(p,key,i):
                    late[i,j]=True
                    h[key][i,j]=4
                    allow[i,j]=(p.calendar[i+1]-p.calendar[i]).days<=7 and (key in 'HF' or fresh[i+1,j])
    return move(p,src,h,shift,permit)


def rules(p):
    p.drop=broad(p)
    return choices(p,source(p),BOOKS)


def prepare(p):
    src=source(p)
    book=mixed(p,choices(p,src,'T'),Scenario(),[('T',)])['T']
    out={0:[],1:[]}
    z=moves(p,np.array([42]))[:,:,0]
    for r in book:
        i,j=p.first+int(r['day']),int(r['j'])
        m=np.log(p.market[i,44,3]/p.market[i,42,0])
        good=np.isfinite(z[i])
        good[j]=False
        d=p.calendar[i].date()
        x=(src.shock[i,j],m if np.isfinite(m) else 0.,float(not np.isfinite(m)),
           np.median(z[i,good]) if good.any() else 0.,float(not good.any()),
           *(float(d.weekday()==w) for w in range(5)),float(d.day),float(d.month),
           float(monthrange(d.year,d.month)[1]-d.day<3))
        for lag in out:
            label=p.band[lag][i]
            c=p.cbr[lag][i]
            old=(*x,float(c!='unknown'),float(c.startswith('meeting')),float(label!='unknown'))
            out[lag].append(opportunity(p,r,old,(float(label in BANDS[1:3]),)))
    return book,out


def gap(p,x):
    net=np.zeros(len(x),np.int64)
    for pos in np.flatnonzero(x['sell']>=54):
        r=x[pos]
        i,j=int(r['day'])+p.first+1,r['j']
        first=p.open[i,j,p.present[i,j]][0]
        net[pos]=cents((Decimal(str(first))-Decimal(str(r['mark'])))*int(r['q']))
    return net


def detail(p,b,arr,cfg):
    extra={}
    b={k:ordered(u) for k,u in b.items()}
    y=b['T']
    oldgap=gap(p,y)
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        bought=x['q']>0
        t=x['trigger_day']
        assert np.array_equal(t,y['trigger_day']) and np.array_equal(x['j'],y['j'])
        parts=(t<p.split,t>=p.split)
        shifted=x['day']>t
        assert np.array_equal(shifted,x['buy']<10)
        assert np.isin(x['day']-t,[0,1]).all()
        assert not np.any(x['next_net'][shifted]) and not np.any(x['future_net'][shifted])
        v.update(crosses(p,x,y))
        def total(values):
            return np.array([values[t].sum() for t in parts])
        i,j=t+p.first,x['j']
        v.update(planned=total(x['early_due']>=51),missed=total(x['early_miss']),
                 delayed=total(shifted),next_filled=total(shifted&bought),
                 after_refusal=total(shifted&bought&(y['q']==0)))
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
        v['ordinary']=distinct((band=='weekday')&(y['q']>0))
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=total(z),eligible=total(z&(y['q']>0)),net=total(z*y['net'])/100,
                      own=total(z*x['net'])/100,filled=total(z&bought),changed=total(z&changed))
        if k not in 'ABC':
            continue
        v['valid_count']=total(bought&assigned)
        v['held_dates']=distinct(assigned&bought)
        v['event_days']=[np.isin(a,BANDS[1:3]).sum() for a in np.split(p.band[0][p.first:],[p.split])]
        v['reached']=distinct(assigned)
        v['also_cbr']=total(assigned&np.char.startswith(p.cbr[0][i],'meeting'))
        v['cbr_missing']=total(assigned&(p.cbr[0][i]=='unknown'))
        crossgap=gap(p,x)
        v['gap_diff']=total(assigned*(crossgap-oldgap))/100
        v['gap_loss']=total(assigned*(crossgap.clip(max=0)-oldgap.clip(max=0)))/100
        v['original_gap']=total(assigned*oldgap)/100
        v['original_down']=total(assigned*oldgap.clip(max=0))/100
        if k=='C':
            assert np.array_equal(x[assigned&bought],b['H'][assigned&bought])
            v['fallback']=total(assigned&(x['status']=='filter'))
            v['other_miss']=total(assigned&~bought&(x['status']!='filter'))
            v['stale']=total(assigned&((p.calendar[i+1]-p.calendar[i]).days.to_numpy()>7))
        if k=='B':
            assert np.array_equal(x[assigned&p.drop[i,j]],b['A'][assigned&p.drop[i,j]])
        v['own_available']=total(x['net']*assigned)/100
        v['risk']=total(assigned*(x['net'].clip(max=0)-y['net'].clip(max=0)))/100
        pre=assigned&bought&~shifted&(x['sell']<54)
        v['before_count']=total(pre)
        v['before']=total(pre*x['net'])/100
        ref=b[dict(A='U',B='V',C='W')[k]]
        v['week']={}
        for name,which in [('ends',BANDS[1:3]),('weekday',('weekday',))]:
            rates=[np.isin(g,which).sum() for g in np.split(p.band[0][p.first:],[p.split])]
            money=total(np.isin(band,which)*(ref['net']-y['net']))/100
            v['week'][name]=dict(days=rates,amount=money)
        f,g=v['week'].values()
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
        t=v['vs_'+d]=(compare if a in SHIFT else changes)(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if a in SHIFT:
            t['scaled']=normalized(scale(p,b[a]),scale(p,b[d]))
        if d=='T':
            v['comparison']=t['scaled']
    return extra




def power(k,s):
    t=s['extra'][k]
    paired=t['vs_T']['paired'] if k=='C' else t['paired']
    return (coverage(s,k+'T') and min(paired)>=20 and min(t['ordinary'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10 and
            (k!='C' or min(t['held_dates'])>=10))


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='UP',B='VQ',C='WR')[k]),
                own=min(t['own_available'])>0,weekday=min(t['split_net'])>0,
                risk=min(t['risk'])>0,night=min(t['gap_loss'])>0,
                opposite=k=='A' or min(t['vs_A' if k=='B' else 'vs_H']['daily'])>0,
                early=k=='C' or min(t['before'])>0,
                timing=min(t['vs_T']['quote' if k=='C' else 'term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))
