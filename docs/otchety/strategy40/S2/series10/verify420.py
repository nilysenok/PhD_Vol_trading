"""Rebuild yesterday's residual, both opening choices and the date split."""
import numpy as np
from statistics import median
from math import log,log1p,isfinite
from book import Scenario
from k12dev import NAMES
from series03.verify import impulses
from series04.verify import reserve,settled
from series05.verify import split_replay
from series07.verify_wait import protect,confirm
from series07.verify_final import flow_check
from .verify418 import estimate,reconstruct,delay_proof
from .study import verify_panel
from .rules420 import BOOKS,CONTRASTS,BANDS


def origin(p):
    z,s,u=list(impulses(p))[1]
    enabled=np.roll(reserve(p,u,5),1,axis=0)
    vals=[np.where(enabled,np.roll(a,1,axis=0),np.nan) for a in (p.close[:,:,45],z,s)]
    return enabled,np.full(z.shape,2),vals


def known(p,i,j,h,lag):
    assert h==2
    labels=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    names=next((x.split() for x in labels if NAMES[j] in x.split()),[])
    x={k:log(p.close[i-1,k,45]/p.close[i-2,k,45]) for k in range(len(NAMES))}
    other=[x[k] for k in x if k!=j and isfinite(x[k])]
    peers=[x[k] for k in x if k!=j and isfinite(x[k]) and NAMES[k] in names]
    yesterday=p.market[i-1,45,3]
    aux=[median(other) if other else np.nan,median(peers) if peers else np.nan,
         log(p.close[i,j,1]/p.close[i-1,j,45]),log(p.market[i,1,3]/yesterday),
         log1p(sum(p.volume[i,j,k]*p.close[i,j,k] for k in (0,1)))]
    result=(x[j],log(yesterday/p.market[i-2,45,3]),p.raw[2][1][i,j],p.raw[2][2][i,j],
            *(a if isfinite(a) else 0. for a in aux),*(not isfinite(a) for a in aux))
    return result,p.answers[i,j,lag][1]


def analyze(p,folder):
    p.raw=origin(p)
    p.answers={}
    for i,j in zip(*np.where(p.raw[0])):
        for lag in (0,1):
            values=estimate(p,i,j,lag)[-1]
            if not values[0]:
                code='no_beta' if i in p.updates[lag] else 'no_update'
            else:
                g=round(float(values[3]),10)
                code='negative' if g<0 else 'positive' if g>0 else 'zero'
                assert p.updates[lag][i][0] not in {t[0] for d,t in p.updates[lag].items() if d<i}
            p.answers[i,j,lag]=(code,values)
    verify_panel(p,folder,known)


def verify420(p,sig):
    def choice(key,i,j,h):
        a=p.answers[i,j,int(key in 'LMN')][0]
        if key=='U':
            return 8,True
        if key in 'BM' and a=='negative':
            return 8,p.close[i,j,1]>p.close[i,j,7]
        return 2,key not in 'AL' or a not in ('negative','zero')
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert limit==224
        if k=='V' or (k in 'CN' and p.answers[i,j,int(k=='N')][0] in ('negative','zero')):
            return 62
        return limit
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entry['T'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            if k in 'CN':
                flow_check(p,b[k],b[r],v[k]['vs_'+r],cfg)
            else:
                confirm(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in BOOKS:
            check(p,k,b[k],b['T'],v[k])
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


def check(p,key,x,y,t):
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changes=[set(),set()]
    spans=np.zeros((2,2),int)
    before=np.zeros(2)
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    for a,b in zip(x,y):
        d,j=int(a['day']),int(a['j'])
        i=d+p.first
        half=int(d>=p.split)
        assert i>p.first and (d,j)==(int(b['day']),int(b['j']))
        spans+=np.outer([p.days[d].year!=p.days[d-1].year,half!=int(d-1>=p.split)],[1,int(a['q']>0)])
        if a['q']:
            before[half]+=int(a['q'])*(a['o']-p.close[i-1,j,45])
        if key not in 'ABCLMN':
            continue
        band=p.answers[i,j,lag][0]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and (a['buy']!=b['buy'] or a['sell']!=b['sell'])
        if band in ('no_beta','no_update'):
            assert np.array_equal(a,b)
        else:
            if b['q']:
                dates[half].add(p.updates[lag][i][0])
            if changed:
                changes[half].add(p.updates[lag][i][0])
        bands[band][half]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
    assert np.array_equal(spans,[t['year_cross'],t['half_cross']])
    assert np.allclose(before,t['before'],rtol=0,atol=1.e-6)
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    assert list(map(len,dates))==t['updates'] and list(map(len,changes))==t['switches']
    total=sum(bands[h] for h in ('positive','negative','zero'))
    assert np.array_equal(total[:,3]/100,t['own_available']) and np.array_equal(total[:,4],t['valid_count'])
