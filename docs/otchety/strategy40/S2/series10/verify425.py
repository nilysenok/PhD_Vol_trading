"""Direct pair selection from past histories, independent alignment and after-entry audit."""
from math import log,fsum,isfinite,sqrt
import numpy as np
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect,base,confirm
from series07.verify_final import flow_check
from .verify_metal import reconstruct,delay_proof,observation
from .verify423 import features as previous
from .support import verify_screen
from .rules425 import BOOKS,CONTRASTS,BANDS


def match(p,i,j,h):
    def changes(v):
        return [b-a for a,b in zip(v,v[1:])]
    def cross(a,b):
        aa,bb=fsum(a)/60,fsum(b)/60
        return fsum((x-aa)*(y-bb) for x,y in zip(a,b))
    history=p.close[i-61:i,:,45]
    if len(history)!=61 or not all(map(isfinite,history[:,j])):
        return None
    own=changes(list(map(log,history[:,j])))
    pairs=[]
    for k,data in enumerate(history.T):
        if k==j or not all(map(isfinite,data)):
            continue
        if round(cross(own,changes(list(map(log,data))))/60,14)<=0:
            continue
        spread=list(map(log,history[:,j]/data))
        x=spread[:-1]
        var=cross(x,x)
        if var==0:
            continue
        inc=changes(spread)
        tilt=round(cross(x,inc)/var,10)
        if tilt<0:
            rms=round(sqrt(fsum(v*v for v in inc)/60),10)
            pairs.append((k,tilt,rms))
    if not pairs:
        return None
    k,tilt,rms=sorted(pairs,key=lambda v:(v[-1],v[0]))[0]
    if all(isfinite(p.close[i,k,t]) for t in range(h-3,h)):
        return k,log(p.close[i,k,h-1]/p.open[i,k,h-3]),tilt,rms
    return None


def factors(p,i,j,k,lag):
    a,z,label=observation(p,i,j,lag)
    if k is None:
        return (*a[:-1],0.,0.,0.,0.,0.),0.,0.,'unpaired'
    b,w,other=observation(p,i,k,lag)
    active=bool(a[-1] and b[-1])
    v=(*a[:-1],*b[5:9],active)
    fx=0. if 'no_beta' in (label,other) else a[1]*(a[5]-b[5])
    if not active:
        return v,fx,0.,'no_update' if label=='no_update' else 'no_fit'
    raw=z[-1]-w[-1]
    sig=round(float(raw),10)
    return v,fx,raw,('zero' if sig==0 else 'down' if sig<0 else 'up')


def features(p,i,j,h,lag):
    x,_=previous(p,i,j,h,lag)
    peer=p.peers[i,j]
    past=(1.,*peer[1:]) if peer else (0.,0.,0.,0.)
    a,e,g,band=p.current[i,j,lag]
    return (*x[:8],*past,*a),(g,)


def analyze(p,folder):
    p.raw=base(p)
    p.answers={}
    p.peers={}
    p.prior={}
    p.current={}
    p.tomorrow={}
    for i,j in zip(*np.where(p.raw[0])):
        p.prior[i,j]='strong'
        pair=p.peers[i,j]=match(p,i,j,p.raw[1][i,j])
        for lag in (0,1):
            p.answers[i,j,lag]=observation(p,i,j,lag)
            p.current[i,j,lag]=factors(p,i,j,pair[0] if pair else None,lag)
    verify_screen(p,folder,features)


def later(p,i,j,lag):
    if (i,j,lag) not in p.tomorrow:
        k=p.peers[i,j][0]
        p.tomorrow[i,j,lag]=factors(p,i+1,j,k,lag)
    return p.tomorrow[i,j,lag]


def verify425(p,sig):
    def choice(key,i,j,h):
        if key=='X':
            return h,True
        peer=p.peers[i,j]
        if not peer:
            return h,False
        k,move=peer[:2]
        gap=round(float(p.raw[2][1][i,j]-move),10)
        _,e,g,band=p.current[i,j,int(key in 'LMNY')]
        if gap>=0 or key=='U':
            return h,gap<0
        if gap>=round(float(e),10):
            return h,False
        if key in 'AL':
            return h,gap<round(float(e+g),10)
        if (key in 'BM' and round(float(g),10)<0) or (key=='W' and band in BANDS[3:]):
            complete=all(isfinite(p.close[i,a,t]) for a in (j,k) for t in range(h,h+3))
            return h+3,complete and p.close[i,k,h+2]>=p.close[i,k,h-1]
        return h,True
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    for key in BOOKS:
        assert np.array_equal(entry[key],sig[key+'entry'])
    def expected(key,i,j,o,q,cost,cfg,limit):
        assert q and limit==224
        if key in 'CNV':
            valid,e,g,_=later(p,i,j,int(key=='N'))
            if valid[-1] and round(float(e if key=='V' else g),10)<0:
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
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changes=[set(),set()]
    peers=[set(),set()]
    amounts=np.zeros((2,2))
    tracking=np.zeros((2,2),int)
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    counts=np.zeros((2,2),int)
    for a,b in zip(x,y):
        d,j=int(a['day']),int(a['j'])
        assert (d,j)==(b['day'],b['j'])
        i=d+p.first
        half=int(d>=p.split)
        delay=int(p.scenario.delay)
        counts[:,half]+=[int(a['q']>0 and a['due']==62),int(a['buy']>p.raw[1][i,j]+delay)]
        if key not in 'ABCLMN':
            continue
        band=p.current[i,j,lag][-1]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and (a['sell']!=b['sell'] or a['buy']!=b['buy'])
        if key in 'CN':
            assert a['q']==b['q']
            active=bool(a['q']) and later(p,i,j,lag)[0][-1]
        else:
            active=band in BANDS[3:]
        if not active:
            assert np.array_equal(a,b)
        else:
            date=p.dates[lag][i+int(key in 'CN')]['source']
            if b['q']:
                dates[half].add(date)
            if changed:
                changes[half].add(date)
            if a['q']:
                k=p.peers[i,j][0]
                peers[half].add((i,k))
                tracking[half,0]+=1
                before=p.open[i,k,a['buy']]
                after=p.open[i+int(a['sell'])//54,k,int(a['sell'])%54]
                if isfinite(before) and isfinite(after):
                    tracking[half,1]+=1
                    amounts[half]+=[a['net'],a['net']-(after-before)*a['debit']/before]
        bands[band][half]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
    assert np.array_equal(counts,[t['short'],t['waited']])
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    assert list(map(len,dates))==t['updates'] and list(map(len,changes))==t['switches']
    if key in 'ABC':
        assert np.array_equal(tracking,t['observed'])
        assert list(map(len,peers))==t['unique_peers']
        for i,label in enumerate(('own_available','split_net')):
            assert np.allclose(amounts[:,i]/100,t[label],atol=1.e-6,rtol=0.)
            assert np.array_equal(tracking[:,1],t[('valid_count','split_count')[i]])
