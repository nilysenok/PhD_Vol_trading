"""Second implementation from announcement intervals, indexed half hours and exact cash."""
from datetime import timedelta
from math import log,isfinite
from statistics import median
import numpy as np
from book import Scenario
from series02.verify import old_median
from series04.verify import settled,reserve
from series05.verify import split_replay
from series07.verify_wait import protect,confirm
from series07.verify_final import flow_check
from check_signals import robust
from .verify_metal import delay_proof
from .notice_model import verify_screen
from .rules429 import BOOKS,CONTRASTS,BANDS


def reconstruct(p,view):
    p.labels={}
    p.notice={}
    for lag in (0,1):
        p.notice[lag]=messages={}
        for i,d in enumerate(p.calendar.date):
            plan={}
            if i>=lag:
                clock=p.calendar[i-lag].date()
                if clock.year>=2015:
                    for date,end in view(clock):
                        assert date<clock and date<end
                        if end>=d:
                            plan.setdefault(date,set()).add(end)
            if plan:
                issue=max(plan.keys())
                target,=plan[issue]
                messages[d]=issue.toordinal()
                label=('meeting_fri' if d.isoweekday()==5 else 'meeting_else') if d==target else (
                       'friday' if d.isoweekday()==5 else 'ordinary')
            else:
                label='unknown'
            p.labels[i,lag]=label


def origin(p):
    hour=np.full(p.open.shape[:2],2)
    values=[np.full(hour.shape,np.nan) for _ in range(3)]
    for h in range(1,11,3):
        data=p.close[:,:,h:h+3]
        valid=np.isfinite(data).all(2)
        move=np.where(valid,np.log(data[:,:,-1]/p.open[:,:,h]),np.nan)
        scale=robust(move)
        accept=(hour==2)&(move<0)&(scale>0)&(move<old_median(move)-3*scale)
        hour[accept]=h+3
        for array,raw in zip(values,[p.open[:,:,h],move,scale]):
            array[accept]=raw[accept]
    signal=reserve(p,hour!=2,1)
    for a in values:
        a[~signal]=np.nan
    hour[~signal]=2
    return signal,hour,values


def features(p,i,j,h,lag):
    d=p.calendar[i].date()
    market=log(p.market[i,h-1,3]/p.market[i,h-3,0])
    peer=[log(p.close[i,t,h-1]/p.open[i,t,h-3]) for t in range(17)
          if t!=j and all(map(isfinite,p.close[i,t,h-3:h]))]
    band=p.labels[i,lag]
    old=(*[a[i,j] for a in p.raw[2][1:]],h,market if isfinite(market) else 0.,not isfinite(market),
         median(peer) if peer else 0.,not peer,*(d.isoweekday()==u for u in range(1,6)),
         d.day,d.month,(d+timedelta(days=3)).month!=d.month,band!='unknown')
    return old,(band in ('meeting_fri','meeting_else'),)


def analyze(p,folder):
    p.raw=origin(p)
    verify_screen(p,folder,features)


def verify429(p,sig):
    def applies(key,i):
        if key in ('A','B','C','L','M','N'):
            return p.labels[i,int(key in ('L','M','N'))].startswith('meeting_')
        if key in ('P','Q','R'):
            return p.calendar[i].isoweekday()==5
        return key!='T'
    def choice(key,i,j,h):
        return (23 if key in ('C','W','N','R') and applies(key,i) else h),True
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    for key in BOOKS:
        assert np.array_equal(entry[key],sig[key+'entry'])
    def attempted(key,i,j,o,q,cfg):
        p.quick=45
        if applies(key,i):
            if key in ('A','U','L','P'):
                p.quick=21
            if key in ('B','V','M','Q'):
                assert p.raw[1][i,j]+cfg.delay<20
                if p.close[i,j,20]>=p.raw[2][0][i,j]:
                    p.quick=21
        return True
    p.attempted=attempted
    def expected(key,i,j,o,q,cost,cfg,limit):
        assert q and limit==224
        return 62
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entry['T'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            (confirm if k in 'CNWR' else flow_check)(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in BOOKS:
            check(p,k,b,v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        if cfg==Scenario():
            y=b['T']
            for field in ('day','j','buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def check(p,key,books,t):
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changes=[set(),set()]
    ordinary=[set(),set()]
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    times=np.zeros((4,2),int)
    before=np.zeros((3,2),np.int64)
    control=dict(A='U',B='V',C='W').get(key,'T')
    money={name:[0,0] for name in ('meeting_fri','friday')}
    for a,b,w in zip(books[key],books['T'],books[control]):
        d,j=int(a['day']),int(a['j'])
        assert (d,j)==(b['day'],b['j'])==(w['day'],w['j'])
        i=d+p.first
        side=int(d>=p.split)
        if a['q']:
            times[:,side]+=[a['early_due']<=22,a['sell']>=54,
                            a['early_due']<=22 and a['sell']>=22,a['buy']>=23]
            if a['sell']<54:
                for col in ('mark','next_net','next_bars','marks','future_net','future_bars'):
                    assert not np.any(a[col])
        if key not in 'ABCLMN':
            continue
        band=p.labels[i,lag]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and (a['sell']!=b['sell'] or a['buy']!=b['buy'])
        if band in money:
            money[band][side]+=int(w['net'])-int(b['net'])
        if band.startswith('meeting_'):
            if b['q']:
                dates[side].add(i)
            if changed:
                changes[side].add(i)
            if a['q'] and a['sell']<22:
                before[0,side]+=1
                before[1,side]+=int(a['net'])
            before[2,side]+=max(0,-int(b['net']))-max(0,-int(a['net']))
        else:
            assert np.array_equal(a,b)
            if b['q'] and band=='friday':
                ordinary[side].add(i)
        bands[band][side]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
    assert np.array_equal(times,[t[k] for k in ('early','missed','crossing','delayed')])
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    for name,group in [('updates',dates),('switches',changes),('ordinary',ordinary)]:
        assert list(map(len,group))==t[name]
    if key in 'ABC':
        total=bands['meeting_fri']+bands['meeting_else']
        assert np.array_equal(total[:,3]/100,t['own_available']) and np.array_equal(total[:,4],t['valid_count'])
        assert np.array_equal(before[0],t['before_count'])
        assert np.array_equal(before[1:]/100,[t['before'],t['risk']])
        for h in (0,1):
            values=[]
            for name in money:
                count=sum(p.labels[i,0]==name and int(i-p.first>=p.split)==h
                          for i in range(p.first,len(p.calendar)))
                assert count==t['friday'][name]['days'][h]
                assert money[name][h]/100==t['friday'][name]['amount'][h]
                values.append(money[name][h]/max(1,count))
            assert abs((values[0]-values[1])/100-t['split_net'][h])<1.e-6
            assert bool(t['split_count'][h])==all(t['friday'][a]['days'][h] for a in money)
