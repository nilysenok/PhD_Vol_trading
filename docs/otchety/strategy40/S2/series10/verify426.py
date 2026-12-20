"""Independently reproduce the ex-ante opportunity and all measured subsets."""
from datetime import datetime,time,timedelta
from math import isfinite,log
import json
import numpy as np
from audit import integer,amount
from k12dev import NAMES,GRID
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect,base
from .verify_metal import reconstruct
from .check_half import observation
from .check_half import close_enough,replay,delay_proof
from .screen import CLOCK,Opportunity
from .support import estimate
from .rules426 import BOOKS,CONTRASTS,BANDS


def proposal(p,r,v,u,lag):
    d,j,h,k=[int(r[name]) for name in ('day','j','hit_day','buy')]
    i=p.first+d
    assert h>0 and r['q']>0 and k==p.raw[1][i,j]
    q,step=int(r['q']),int(r['lot'])
    n=q//step//2*step
    other=next((s for s in range(46,53) if isfinite(p.open[i+h,j,s]) and n),None)
    def clock_day(delta):
        return datetime.combine(p.days[d+delta].date(),time.min,tzinfo=CLOCK)
    def stamp(t):
        return clock_day(t//54)+timedelta(minutes=int(GRID[t%54]))
    current=stamp(h*54+46)
    end=stamp(int(r['sell']))
    early=late=None
    gain=0.
    if other is not None:
        early=stamp(54*h+other)+timedelta(microseconds=2)
        late=end
        def value(o,size):
            a=amount(o,size,-2)
            return integer(a)-integer(a/2000)
        first=p.open[i+h,j,other]
        change=value(first,n)-value(first,q)+value(r['x'],q-n)
        gain=change*1.e4/int(r['debit'])
    assert r['screen_value']==gain and r['screen_sale']==(0 if not other else 54*h+other)
    a,z,label=observation(p,i+h,j,lag)
    market=p.market[i+h,45,3]/p.market[i,k,0]
    anchor,shock,scale=(col[i,j] for col in p.raw[2])
    old=(shock,scale,k,h,log(r['o']/anchor),log(p.close[i+h,j,45]/r['o']),
         (q-n)/q,n>0,log(market) if isfinite(market) else 0.,not isfinite(market),*a)
    new=(p.dates[lag][i+h]['m'],z[-1]) if a[-1] else (0.,0.)
    assert np.allclose(old,v,rtol=1.e-9,atol=1.e-10) and np.allclose(new,u,rtol=1.e-9,atol=1.e-10)
    return Opportunity(NAMES[j],tuple(v),tuple(u),current,clock_day(h),current,current+timedelta(microseconds=1),
                       early,late,end+timedelta(minutes=10),gain,0.,0.)


def analyze(p,folder):
    p.raw=base(p)
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['X'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    for r in book:
        h=close_enough(p,int(r['day'])+p.first,r['j'],r['o']) if r['q'] else 0
        assert h==r['hit_day']
        if not h:
            assert not r['screen_value'] and not r['screen_sale']
    active=book[book['hit_day']>0]
    assert x.shape[:2]==z.shape[:2]==(2,len(active))
    rows={lag:[proposal(p,r,v,u,lag) for r,v,u in zip(active,x[lag],z[lag])] for lag in (0,1)}
    report=json.loads((folder/'screen.json').read_text())
    output,forecasts,folds,ok=estimate(rows)
    assert report['comparisons']==output and report['ok']==ok
    assert (report['count'],report['filled'])==(len(book),(book['q']>0).sum())
    assert json.loads((folder/'folds.json').read_text())==json.loads(json.dumps(folds))
    for k,data in forecasts.items():
        assert [list(r) for r in data]==json.loads((folder/(k+'.json')).read_text())
    p.screen_book=book
    p.screen_ok=ok


def verify426(p,sig):
    entry=protect(p,sig,p.raw,BOOKS,lambda key,i,j,h:(h,True),{})
    p.special_replay=replay
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'X',cfg,entry['X'],wallet)
    def prove(b,v,cfg):
        for k in BOOKS:
            check(p,k,b[k],b['T'],v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        if cfg==Scenario():
            y=b['X']
            for field in ('day','j','buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def check(p,key,x,y,t):
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changes=[set(),set()]
    counts=np.zeros((2,12),np.int64)
    fees=np.zeros(3,np.int64)
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    for a,b in zip(x,y):
        for name in ('day','j','buy','hit_day','o','guard','posted','q','debit'):
            assert a[name]==b[name]
        d,j,h=int(a['day']),int(a['j']),int(a['hit_day'])
        side=int(d>=p.split)
        sold=int(a['trim_q']>0)
        if key not in 'XU':
            for name in ('trim_q','trim_sell','trim_fee','trim_credit'):
                assert a[name]==b[name]
        if not a['q']:
            assert not any(a[name] for name in ('hit_day','fact','next_fact','trim_q','trim_due','trim_sell'))
        fees+=[a['fee_buy'],a['trim_fee'],a['fee_final']]
        counts[side,:8]+=[int(h>0),sold,int(sold and a['due']<224),int(a['trim_miss']),
                          int(a['q']>0 and not h),int(a['net']) if not h else 0,
                          int(d<p.split<=d+h),int(p.days[d].year!=p.days[d+h].year)]
        if key not in 'ABCLMN':
            continue
        band='refused' if not a['q'] else 'no_hit' if not h else 'no_size'
        if sold:
            _,_,band=observation(p,d+p.first+h,j,lag)
            if band not in BANDS:
                band='no_fit'
        changed=a['sell']!=b['sell']
        bands[band][side]+=[1,int(a['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
        fact=int(a['fact'])
        if key in 'BCMN':
            if fact and not a['next_fact']:
                counts[side,8:10]+=[1,int(a['net'])]
            fact=int(a['next_fact']) if fact else 0
        if fact:
            dates[side].add(fact)
            counts[side,10:]+=[1,int(a['net'])]
            if changed:
                changes[side].add(fact)
        else:
            assert not changed and a['net']==b['net']
    assert np.array_equal(fees/100,t['fees'])
    for idx,name in enumerate(('hit','retained','short','lost','unreached','without','crossed','changed_year')):
        assert np.array_equal(counts[:,idx]/(100 if idx==5 else 1),t[name])
    if key not in 'ABCLMN':
        return
    if key in 'BCMN':
        assert np.array_equal(counts[:,8],t['no_later']) and np.array_equal(counts[:,9]/100,t['no_later_net'])
    assert np.array_equal(counts[:,10],t['valid_count']) and np.array_equal(counts[:,11]/100,t['own_available'])
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    assert list(map(len,dates))==t['updates'] and list(map(len,changes))==t['switches']
    if key in 'ABC':
        term=np.zeros(2,np.int64)
        for a,b in zip(x,y):
            term[int(a['day']>=p.split)]+=int(a['credit']-a['fee_final']-b['credit']+b['fee_final'])
        assert np.array_equal(term/100,t['vs_T']['term'])
