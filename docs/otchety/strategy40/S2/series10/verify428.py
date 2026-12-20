"""Reconstruct cancellation from two symmetric polynomials, with integer arithmetic."""
from math import isqrt
import numpy as np
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect,base,confirm
from series07.verify_final import flow_check
from .verify_metal import reconstruct,delay_proof,observation
from .verify423 import features as previous
from .support import verify_screen
from .rules428 import BOOKS,CONTRASTS,BANDS
from decimal import Decimal


def to_units(x):
    return int(Decimal(str(round(float(x),10)))*Decimal('1e10'))


def roots(total,product):
    d=isqrt(total**2-4*product)
    assert d*d==total**2-4*product and (d+total)%2==0
    return (total-d)//2,(total+d)//2


def recover(f,m,e,g):
    c=14000000
    total,product=f+m,f*m
    lower,upper=roots(e+g,e*g)
    assert sorted([e,g])==[lower,upper] and sorted([f,m])==list(roots(total,product))
    if product>=0 or -product<max(2*total**2,c*(c+abs(total))):
        return 'ordinary',(0,0,0),lower,upper
    low_is_down=(e==lower and f<0 or g==lower and m<0)
    harm=(lower if low_is_down else upper)<=-c
    help_=(upper if low_is_down else lower)>=c
    return {0:'neutral',1:'help',2:'harm',3:'both'}[2*harm+help_],(1,harm,help_),lower,upper


def values(p,i,j,lag,record):
    a,z,_=record
    f=to_units(a[1])
    m=to_units(p.dates[lag][i].get('m',0.))
    e=to_units(a[1]*a[5])
    g=to_units(z[-1])
    status,flags,low,high=recover(f,m,e,g)
    if not a[-1]:
        status,flags=('no_fit' if a[4] else 'no_update'),(0,0,0)
    x=(a[0],f*1e-10,*a[2:9],m*1e-10,(f+m)*1e-10,f*m*1e-20,
       e*1e-10,g*1e-10,(e+g)*1e-10,e*g*1e-20,a[-1])
    return status,flags,(f+m,e+g,low,high),x


def features(p,i,j,h,lag):
    x,z=previous(p,i,j,h,lag)
    _,flags,_,v=p.current[i,j,lag]
    return (*x[:8],*v),flags


def analyze(p,folder):
    p.raw=base(p)
    p.answers={}
    p.current={}
    p.prior={}
    p.tomorrow={}
    for i,j in zip(*np.where(p.raw[0])):
        p.prior[i,j]='strong'
        for lag in (0,1):
            a=p.answers[i,j,lag]=observation(p,i,j,lag)
            p.current[i,j,lag]=values(p,i,j,lag,a)
    verify_screen(p,folder,features)


def later(p,i,j,lag):
    if p.current[i,j,lag][0] not in BANDS[3:]:
        return 'no_start'
    if (i,j,lag) not in p.tomorrow:
        rec=observation(p,i+1,j,lag)
        p.tomorrow[i,j,lag]=values(p,i+1,j,lag,rec)[0]
    return p.tomorrow[i,j,lag]


def verify428(p,sig):
    def choice(key,i,j,h):
        label,flags,sums,_=p.current[i,j,int(key in 'LMNY')]
        if label in BANDS[:2] or key=='X':
            return h,True
        drop=to_units(p.raw[2][1][i,j])
        if key=='U':
            return h,sums[0]>drop
        if drop>=sums[1]:
            return h,False
        if key in 'AL':
            return h,label not in ('both','harm')
        if key in 'BM':
            return h,label in ('both','help')
        if key=='W':
            return h,not flags[0] or sums[2]>-14000000
        if key=='P':
            return h,flags[0] and sums[3]>=14000000
        return h,True
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    for key in BOOKS:
        assert np.array_equal(entry[key],sig[key+'entry'])
    def expected(key,i,j,o,q,cost,cfg,limit):
        assert q and limit==224
        if key in 'CNV':
            now=later(p,i,j,int(key=='N'))
            if now=='ordinary' or key=='V' and now in BANDS[3:]:
                return 62
        return 224
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'X',cfg,entry['X'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            (flow_check if k in 'CN' else confirm)(p,b[k],b[r],v[k]['vs_'+r],cfg)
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
    amounts=np.zeros(2,np.int64)
    acquired=np.zeros(2,int)
    missing=np.zeros(2,int)
    persisted=np.zeros(2,int)
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changes=[set(),set()]
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    counts=np.zeros((2,2),int)
    for a,b in zip(x,y):
        d,j=int(a['day']),int(a['j'])
        assert (d,j)==(b['day'],b['j'])
        i=d+p.first
        half=int(d>=p.split)
        assert int(a['buy'])==p.raw[1][i,j]+int(p.scenario.delay)
        counts[0,half]+=int(a['q']>0 and a['due']==62)
        if key not in 'ABCLMN':
            continue
        band=p.current[i,j,lag][0]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and (a['sell']!=b['sell'] or a['buy']!=b['buy'])
        if key in 'CN':
            assert a['q']==b['q']
            state=later(p,i,j,lag) if a['q'] else 'absent'
            missing[half]+=int(state in BANDS[:2])
            persisted[half]+=int(state in BANDS[3:])
        else:
            state=band
        if state not in BANDS[2:]:
            assert np.array_equal(a,b)
        else:
            date=p.dates[lag][i+int(key in 'CN')]['source']
            if b['q']:
                dates[half].add(date)
            if changed:
                changes[half].add(date)
            if a['q']:
                amounts[half]+=int(a['net'])
                acquired[half]+=1
        bands[band][half]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
    if key in 'CN':
        assert np.array_equal(t['next_absent'],missing) and np.array_equal(t['persisted'],persisted)
    assert np.array_equal(counts,[t['short'],t['waited']])
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    assert list(map(len,dates))==t['updates'] and list(map(len,changes))==t['switches']
    if key in 'ABC':

        assert np.array_equal(amounts/100,t['own_available']) and np.array_equal(acquired,t['valid_count'])

        subset=sum(bands[code] for code in BANDS[3:])
        assert np.array_equal(t['split_count'],subset[:,4])
        assert np.array_equal(t['split_net'],subset[:,3]/100)
