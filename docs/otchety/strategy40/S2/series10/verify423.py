"""Rebuild every nonleader appointment and verify both calendars of metal data."""
from math import isfinite,log
from statistics import median,stdev,mean
import numpy as np
from k12dev import NAMES
from book import Scenario
from series02.verify import old_median
from series04.verify import reserve,settled
from check_signals import robust
from series05.verify import split_replay
from series07.verify_wait import protect
from series07.verify_final import flow_check
from .verify_metal import reconstruct,delay_proof,observation,verify_screen
from .rules423 import BOOKS,CONTRASTS,BANDS


def origin(p):
    movements={}
    for t in range(1,41,3):
        data=p.close[:,:,t:t+3]
        movements[t]=np.where(np.isfinite(data).all(2),np.log(data[:,:,-1]/p.open[:,:,t]),np.nan)
    pooled=np.stack([movements[t] for t in range(7,41,3)],1).reshape(-1,len(NAMES))
    common=robust(pooled)[::12]
    h=np.zeros(common.shape,int)
    values=[np.full_like(common,np.nan) for _ in range(3)]
    for t in range(7,41,3):
        y=movements[t]
        sigma=robust(y)
        mask=((h==0)&(common>0)&(sigma>0)&np.isfinite(movements[t-3]+movements[t-6])
              &(y<0)&(y<old_median(y)-3*sigma))
        h[mask]=t+3
        for array,raw in zip(values,[p.open[:,:,t],y,sigma]):
            array[mask]=raw[mask]
    return reserve(p,h>0,4),h,values


def features(p,i,j,h,lag):
    group=next((x.split() for x in ('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM')
                if NAMES[j] in x.split()),[])
    v={name:log(p.close[i,k,h-1]/p.open[i,k,h-3]) for k,name in enumerate(NAMES)
       if k!=j and all(map(isfinite,p.close[i,k,h-3:h]))}
    peers=[v[name] for name in group if name in v]
    mid=median(peers) if peers else median(v.values()) if v else 0.
    m=log(p.market[i,h-1,3]/p.market[i,h-3,0])
    x=(*[a[i,j] for a in p.raw[2][1:]],h,m if isfinite(m) else 0.,not isfinite(m),mid,not peers,
       p.prior[i,j]=='strong')
    a,z,label=p.answers[i,j,lag]
    return (*x,*a),z


def analyze(p,folder):
    p.raw=origin(p)
    p.answers={}
    p.prior={}
    for i,j in zip(*np.where(p.raw[0])):
        old=p.close[i-50:i,j,45]
        v='absent'
        if len(old)==50 and all(map(isfinite,old)) and max(old)>min(old):
            v='strong' if old[-1]>mean(old)+stdev(old) else 'weak'
        p.prior[i,j]=v
        for lag in (0,1):
            p.answers[i,j,lag]=observation(p,i,j,lag)
    verify_screen(p,folder,features)


def attempt(p,key,i,j,opening,q,cfg):
    if key not in ('C','V','N'):
        return False
    if key!='V' and p.answers[i,j,int(key=='N')][-1]!='negative':
        return False
    return p.raw[2][0][i,j]<=p.close[i,j,45]


def verify423(p,sig):
    def choice(key,i,j,h):
        lag=int(key in 'LMNY')
        a,z,label=p.answers[i,j,lag]
        strong=p.prior[i,j]=='strong'
        if key in 'XU':
            return h,key=='X' or strong
        bad=round(float(a[1]*a[5]),10)<=round(float(p.raw[2][1][i,j]),10)
        if bad and label not in ('no_beta','no_update'):
            return h,False
        if key=='W':
            return h,True
        if key in 'AL' and label=='negative':
            return h,False
        if key in 'BM' and label=='positive' and round(float(z[4]),10)>0 and p.prior[i,j]=='weak':
            return h,True
        return h,strong
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    p.attempted=lambda *args:attempt(p,*args)
    p.quick=50
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'X',cfg,entry['X'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            flow_check(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in BOOKS:
            check(p,k,b[k],b['Y' if k in 'LMN' else 'T'],v[k])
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
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    counts=np.zeros((4,2),int)
    for a,b in zip(x,y):
        d,j=int(a['day']),int(a['j'])
        assert (d,j)==(b['day'],b['j'])
        i=d+p.first
        half=int(d>=p.split)
        if a['q']:
            counts[:,half]+=[int(a['early_due']>0),int(a['early_miss']),
                             int(p.prior[i,j]=='strong'),int(p.prior[i,j]=='weak')]
        if key not in 'ABCLMN':
            continue
        band=p.answers[i,j,lag][2]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and a['sell']!=b['sell']
        if a['q'] and b['q']:
            assert a['q']==b['q'] and a['o']==b['o']
        if band not in ('positive','negative','zero'):
            assert np.array_equal(a,b)
        else:
            if b['q'] or a['q']:
                dates[half].add(p.dates[lag][i]['source'])
            if changed:
                changes[half].add(p.dates[lag][i]['source'])
        bands[band][half]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
    assert np.array_equal(counts,[t[k] for k in ('early','missed','leader','other')])
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    assert list(map(len,dates))==t['updates'] and list(map(len,changes))==t['switches']
    total=sum(bands[h] for h in ('positive','negative','zero'))
    assert np.array_equal(total[:,3]/100,t['own_available']) and np.array_equal(total[:,4],t['valid_count'])
