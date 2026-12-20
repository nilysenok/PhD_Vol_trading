"""Count superior claims independently and reassemble simultaneous financial losses."""
from math import log,isfinite
import numpy as np
from book import Scenario
from k12dev import NAMES
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect,confirm
from series07.verify_final import flow_check
from .verify_metal import reconstruct,delay_proof,observation
from .verify420 import origin
from .support import verify_screen
from .rules427 import BOOKS,CONTRASTS,BANDS


def state(p,day,H,lag):
    data={j:observation(p,day,j,lag) for j in H}
    f=p.dates[lag][day]
    e={j:v[0][5]*f['f'] for j,v in data.items()}
    g={j:v[1][-1] for j,v in data.items()}
    def rounded(v):
        return {k:round(float(v[k]),10) for k in H}
    E,G,S=rounded(e),rounded(g),rounded({j:g[j]+e[j] for j in H})
    n=len(H)
    active=n>1 and all(v[0][-1] for v in data.values())
    A={k for k in H if E[k]<0 and active}
    B={k for k in H if G[k]<0 and active}
    opposite=({k for k in A if G[k]>0}|{k for k in B if E[k]>0})
    shares=[len(items)/n for items in (A,B,A&B,opposite)]
    label='alone' if n<2 else 'no_update' if not f['source'] else 'no_fit' if not active else (
          'joint' if len(A&B)*2>n else 'mixed' if opposite else 'other')
    return label,shares,data,(E,G,S),opposite


def analyze(p,folder):
    p.raw=origin(p)
    p.answers={}
    p.roster={}
    p.after={}
    sectors=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    for i in np.flatnonzero(p.raw[0].any(axis=1)):
        prior,today=p.close[i-2:i,:,45]
        names=[NAMES[k] for k in range(len(today)) if prior[k]>today[k]]
        freq=[len(set(names)&set(g.split()))/len(g.split()) for g in sectors]
        complete=all(isfinite(v) for v in [*prior,*today])
        H=p.roster[i]=[k for k in range(len(NAMES)) if p.raw[0][i,k]]
        wide=freq+[len(names)/17] if complete else [-1]*5
        price={k:round(float(p.raw[2][1][i,k]),10) for k in H}
        for lag in (0,1):
            band,shares,data,(E,G,S),opp=state(p,i,H,lag)
            active=band in BANDS[3:]
            for j in H:
                def before(order):
                    def rank(k):
                        return (order(k) if active else 0,price[k],k)
                    return 2*sum(rank(k)<rank(j) for k in H)<len(H)
                base=before(lambda k:-S[k])
                rights=dict(T=base,Y=base,X=True,U=before(lambda k:0),
                            P=base and shares[0]<=.5,I=base and shares[1]<=.5,
                            Q=before(lambda k:-E[k]),J=before(lambda k:-G[k]),R=base,K=base)
                a,b,c='LMN' if lag else 'ABC'
                rights[a]=base and shares[2]<=.5
                rights[b]=before(lambda k:(k not in opp,-S[k]))
                rights[c]=base
                gap=log(p.close[i,j,1]/today[j])
                m=log(p.market[i-1,45,3]/p.market[i-2,45,3])
                u,z,_=data[j]
                x=(p.raw[2][1][i,j],p.raw[2][2][i,j],m,gap if isfinite(gap) else 0.,not isfinite(gap),
                   *wide,len(H),base,*u,p.dates[lag][i].get('m',0.),u[5]*u[1],z[-1],*shares[:2],active)
                p.answers[i,j,lag]=band,rights,x,tuple(shares[2:])
    verify_screen(p,folder,lambda p,i,j,h,lag:p.answers[i,j,lag][2:])


def later(p,i,lag):
    if (i,lag) not in p.after:
        p.after[i,lag]=state(p,i+1,p.roster[i],lag)[:2]
    return p.after[i,lag]


def verify427(p,sig):
    def choice(key,i,j,h):
        return 2,p.answers[i,j,int(key in 'LMNY')][1][key]
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    for key in BOOKS:
        assert np.array_equal(entry[key],sig[key+'entry'])
    def expected(key,i,j,o,q,cost,cfg,limit):
        assert q and limit==224
        if key in 'CNKR':
            label,shares=later(p,i,int(key=='N'))
            if (key in 'CN' and label=='joint' or key=='R' and shares[0]>.5 or key=='K' and shares[1]>.5):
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
            check(p,k,b[k],b['Y' if k in 'LMN' else 'T'],v[k],cfg)
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        for key,controls in zip('ABC',('TPI','TQJ','TRK')):
            for h in range(2):
                size={k:v[k]['capital_time'][h] for k in key+controls}
                scale=min(size.values())
                assert v[key]['split_count'][h]==int(scale>0)
                if scale>0:
                    def per(k):
                        return v[k]['simultaneous'][h]/size[k]
                    improvement=scale*(min(map(per,controls))-per(key))
                    assert abs(improvement-v[key]['split_net'][h])<1.e-6
        if cfg==Scenario():
            y=b['X']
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
        n=int(r['sell'])//54
        assert n in (1,4)
        cash[d,j]=r['net']-r['next_net']
        cash[d+1:d+1+n,j]=r['future_net'][:n]
        for step,count in enumerate([r['bars'],*r['future_bars'][:n]]):
            total=np.isfinite(p.close[p.first+d+step,j]).sum()
            capital[int(d+step>=p.split)]+=count/total*int(r['debit'])/cfg.reserve
    assert np.allclose(t['capital_time'],capital,rtol=1e-10,atol=1e-9)
    for half,subset in enumerate(np.split(cash,[p.split])):
        loss=sum(-row[row<0].sum() for row in subset if sum(row<0)>1)
        assert loss==round(t['simultaneous'][half]*100)

        costs=[sum(-n for n in z if n<0) if sum(z<0)>1 else 0 for z in subset]
        assert max(costs)==round(t['worst'][half]*100)
    amounts=np.zeros(2,np.int64)
    acquired=np.zeros(2,int)
    missing=np.zeros(2,int)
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
        assert int(a['buy'])==2+int(cfg.delay)
        counts[0,half]+=int(a['q']>0 and a['due']==62)
        if key not in 'ABCLMN':
            continue
        band=p.answers[i,j,lag][0]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and (a['sell']!=b['sell'] or a['buy']!=b['buy'])
        if key in 'CN':
            assert a['q']==b['q']
            state=later(p,i,lag)[0] if a['q'] else 'absent'
            missing[half]+=int(state=='no_update')
        else:
            state=band
        if state not in BANDS[3:]:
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
        assert np.array_equal(t['no_next'],missing)
    assert np.array_equal(counts,[t['short'],t['waited']])
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    assert list(map(len,dates))==t['updates'] and list(map(len,changes))==t['switches']
    if key in 'ABC':

        assert np.array_equal(amounts/100,t['own_available']) and np.array_equal(acquired,t['valid_count'])
