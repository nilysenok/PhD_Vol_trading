"""Independently recover the strong cohort, signs, eligibility, sale limit and first hit."""
from math import exp,log
import numpy as np
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect,base
from series07.verify_final import flow_check
from .verify_metal import reconstruct,delay_proof,observation
from .verify423 import features as previous
from .support import verify_screen
from .rules424 import BOOKS,CONTRASTS,BANDS


def attributes(p,i,j,lag):
    a,z,label=p.answers[i,j,lag]
    if not a[-1]:
        return label,(0.,)*10
    f=a[1]
    obs=p.dates[lag][i]
    codes=obs['codes']
    signs=[]
    impact=[]
    for val in codes:
        price=round(float(val),10)
        signs.append(1 if price>0 else -1 if price<0 else 0)
        impact.append(round(float((val-a[6]-a[7]*f)*a[8]),10))
    mix=1 in signs and -1 in signs
    loss=max(impact)<0
    name=('mix' if mix else 'same')+('_loss' if loss else '_ok')
    return name,(*(v-obs['m'] for v in codes),*signs,mix,loss)


def features(p,i,j,h,lag):
    x,z=previous(p,i,j,h,lag)
    _,new=attributes(p,i,j,lag)
    prices=range(h-3,h)
    width=log(max(p.high[i,j,t] for t in prices)/min(p.low[i,j,t] for t in prices))
    mean=p.dates[lag][i].get('m',0.)
    return (*x[:-1],width,mean,z[-1],x[-1]),new


def analyze(p,folder):
    p.raw=base(p)
    p.answers={}
    p.prior={}
    for i,j in zip(*np.where(p.raw[0])):
        p.prior[i,j]='strong'
        for lag in (0,1):
            p.answers[i,j,lag]=observation(p,i,j,lag)
    verify_screen(p,folder,features)


def attempt(p,key,i,j,opening,q,cfg):
    if key not in ('C','V','N'):
        return False
    lag=int(key=='N')
    a,z,_=p.answers[i,j,lag]
    if not a[-1] or (key!='V' and not attributes(p,i,j,lag)[1][-2]):
        return False
    move=round(float(a[1]*a[5]+z[-1]),10)
    level=p.raw[2][0][i,j]*exp(move if move<0 else 0.)
    start=p.raw[1][i,j]+cfg.delay+1
    hits=np.where(p.close[i,j,start:51]>=level)[0]
    if hits.size:
        p.quick=int(start+hits[0]+1)
        return True
    return False


def verify424(p,sig):
    def choice(key,i,j,h):
        lag=int(key in 'LMNY')
        a,z,label=p.answers[i,j,lag]
        if key=='X' or label in ('no_beta','no_update'):
            return h,True
        est=a[1]*a[5]+(0. if key=='U' else z[-1])
        if round(float(est),10)<=round(float(p.raw[2][1][i,j]),10):
            return h,False
        if key=='W':
            return h,round(float(z[-1]),10)>=0
        if a[-1]:
            mix,loss=attributes(p,i,j,lag)[1][-2:]
            if key in 'AL':
                return h,mix
            if key in 'BM':
                return h,not loss
        return h,True
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    p.attempted=lambda *args:attempt(p,*args)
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
        band=attributes(p,i,j,lag)[0]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and a['sell']!=b['sell']
        if a['q'] and b['q']:
            assert a['q']==b['q'] and a['o']==b['o']
        if band not in BANDS[3:]:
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
    total=sum(bands[h] for h in BANDS[3:])
    assert np.array_equal(total[:,3]/100,t['own_available']) and np.array_equal(total[:,4],t['valid_count'])
    divided=bands['mix_loss']+bands['mix_ok']
    assert np.array_equal(divided[:,3]/100,t['split_net'])
    assert np.array_equal(divided[:,4],t['split_count'])
