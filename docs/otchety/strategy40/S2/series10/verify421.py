"""Reconstruct group breadth, rankings, simultaneous losses and all order rights."""
from math import log,isfinite,fsum
import numpy as np
from k12dev import NAMES
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect,confirm
from .verify418 import estimate,reconstruct,delay_proof
from .verify420 import origin
from .study import verify_panel
from .rules421 import BOOKS,CONTRASTS,BANDS


def analyze(p,folder):
    p.raw=origin(p)
    p.answers={}
    sectors=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    for i in np.flatnonzero(p.raw[0].any(axis=1)):
        prior,today=p.close[i-2:i,:,45]
        names=[NAMES[k] for k in range(len(today)) if prior[k]>today[k]]
        freq=[len(set(names)&set(g.split()))/len(g.split()) for g in sectors]
        complete=all(isfinite(v) for v in [*prior,*today])
        H=[k for k in range(len(NAMES)) if p.raw[0][i,k]]
        mass=complete and len(names)>8 and sum(v>.5 for v in freq)>=3 and len(H)>1
        shares=freq+[len(names)/17] if complete else [-1]*5
        z={k:round(float(p.raw[2][1][i,k]),10) for k in H}
        for lag in (0,1):
            values={k:estimate(p,i,k,lag)[3] for k in H}
            g={k:round(float(obs[3]),10) for k,obs in values.items()}
            for j in H:
                def before(order):
                    return not mass or 2*sum(order(k)<order(j) for k in H)<len(H)
                base=before(lambda k:(z[k],k))
                permissions=dict(T=base,U=True,V=before(lambda k:(-z[k],k)))
                a,b,c='LMN' if lag else 'ABC'
                permissions.update(dict.fromkeys((a,b,c),base))
                code='ordinary' if not mass else 'no_update' if i not in p.updates[lag] else 'no_beta'
                additional=(0.,)*4
                if mass and all(w[0] for w in values.values()):
                    code='zero' if not g[j] else 'negative' if g[j]<0 else 'positive'
                    permissions[a]=base and g[j]>=0
                    permissions[b]=g[j]>0
                    permissions[c]=before(lambda k:(-g[k],z[k],k))
                    additional=(1.,sum(v<0 for v in g.values())/len(H),
                                fsum(g.values())/len(H),sum(v>g[j] for v in g.values())/len(H))
                ratio=p.close[i,j,1]/today[j]
                x=(p.raw[2][1][i,j],p.raw[2][2][i,j],log(p.market[i-1,45,3]/p.market[i-2,45,3]),
                   log(ratio) if isfinite(ratio) else 0.,not isfinite(ratio),*shares,len(H),base,*values[j])
                p.answers[i,j,lag]=code,permissions,x,additional
    verify_panel(p,folder,lambda p,i,j,h,lag:p.answers[i,j,lag][2:])


def verify421(p,sig):
    def choice(key,i,j,h):
        return 2,p.answers[i,j,int(key in 'LMN')][1][key]
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    for k in entry:
        assert np.array_equal(entry[k],sig[k+'entry'])
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entry['T'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            confirm(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in BOOKS:
            check(p,k,b[k],b['T'],v[k],cfg)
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


def check(p,key,x,y,t,cfg):
    cash=np.zeros((len(p.days),17),np.int64)
    capital=np.zeros(2)
    for r in x[x['q']>0]:
        d,j=int(r['day']),int(r['j'])
        assert r['sell']//54==4
        cash[d,j]=r['net']-r['next_net']
        cash[d+1:d+5,j]=r['future_net'][:4]
        for step,count in enumerate([r['bars'],*r['future_bars'][:4]]):
            total=np.isfinite(p.close[p.first+d+step,j]).sum()
            capital[int(d+step>=p.split)]+=count/total*int(r['debit'])/cfg.reserve
    assert np.allclose(t['capital_time'],capital,rtol=1e-10,atol=1e-9)
    for half,subset in enumerate(np.split(cash,[p.split])):
        loss=sum(-row[row<0].sum() for row in subset if sum(row<0)>1)
        assert loss==round(t['simultaneous'][half]*100)
        select=(x['day']>=p.split)==bool(half)
        assert t['entry_count'][half]==sum(x['q'][select]>0)
        assert round(t['entry_net'][half]*100)==x['net'][select].sum()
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
        if band in ('no_beta','no_update','ordinary'):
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
