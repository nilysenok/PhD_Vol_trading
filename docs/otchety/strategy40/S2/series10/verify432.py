"""Reconstruct the initial annual clock and align trades to their original decision."""
from datetime import date,timedelta
from fractions import Fraction
from math import log,isfinite
from statistics import median
import numpy as np
from audit import integer
from k12dev import NAMES
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import confirm
from series07.verify_final import protected_fill
from .verify_metal import delay_proof
from .dawn_check import reconstruct,assign,pairs,features,rank,why
from .dawn_model import verify_screen
from .rules432 import BOOKS,CONTRASTS,BANDS


def analyze(p,folder):
    p.raw=rank(p)
    verify_screen(p,folder,features)


def verify432(p,sig):
    active,fields,protect=p.raw
    entries={}
    for k in BOOKS:
        ref=np.full(active.shape,-1,int)
        slot=np.full(active.shape,2)
        reasons=np.zeros_like(active,dtype=int)
        approved=np.zeros_like(active)
        limit=np.full(active.shape,224)
        values=[np.full(active.shape,np.nan) for _ in range(3)]
        for i,j in zip(*np.where(active)):
            t,h,decision=assign(p,k,i,j)
            wait=t>i
            assert ref[t,j]==-1
            slot[t,j]=h
            ref[t,j]=i-p.first
            limit[t,j]=224-54*int(wait)
            for x,y in zip(fields,values):
                y[t,j]=x[i,j]
            approved[t,j]=decision and isfinite(p.close[t,j,h-1])
            if wait and k in 'CK':
                reasons[t,j]=why(p,i,j,k)
                assert (reasons[t,j]==1)==approved[t,j]
        assert np.array_equal(reasons[p.first:],sig[k+'episode'])
        entries[k]=slot[p.first:]
        for name,expected in [('entry',slot),('signal',ref>=0),('accept',approved),('anchor',limit),
                              ('trigger_day',ref)]:
            assert np.array_equal(sig[k+name],expected[p.first:])
        for name,field in zip(('reference','shock','scale'),values):
            assert np.allclose(sig[k+name],field[p.first:],atol=1.e-12,rtol=0,equal_nan=True)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
    def attempt(k,i,j,o,q,cfg):
        p.quick=8
        return entries[k][i-p.first,j]<45
    def normal(k,i,j,o,q,cost,cfg,limit):
        assert limit==224
        return 62+cfg.delay
    p.attempted,p.expected=attempt,normal
    p.submitted=lambda *args:protected_fill(*args,p)
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'F',cfg,entries['F'],wallet)
    def prove(b,v,cfg):
        original={}
        aligned={}
        for k,r in b.items():
            original[k]=r[np.argsort(r['trigger_day'])]
            x=aligned[k]=original[k].copy()
            assert np.array_equal(x['trigger_day'],np.flatnonzero(active[p.first:].any(1)))
            assert np.array_equal(r['trigger_day'],sig[k+'trigger_day'][r['day'],r['j']])
            assert np.all(x['trigger_day'][1:]>x['trigger_day'][:-1])
            for a in x:
                shift=int(a['day'])-int(a['trigger_day'])
                assert shift in (0,1)
                if a['q']:
                    a['buy']+=54*shift
                    a['sell']+=54*shift
                    assert a['buy']<a['sell'] and (a['sell']<=52 and shift==0 or 62+cfg.delay<=a['sell']<=106)
                    if a['sell']<54 or shift:
                        assert not any(np.any(a[f]) for f in ('mark','next_net','next_bars','marks',
                                                               'future_net','future_bars'))
                a['day']=a['trigger_day']
        for k,d in CONTRASTS:
            data=v[k]['vs_'+d]
            confirm(p,aligned[k],aligned[d],dict(data,paired_raw=data['shared']),cfg)
        for k in BOOKS:
            check(p,k,original,v[k])
            if k in 'ABC':
                pairs(p,k,original,v[k])
                assert v[k]['screen_ok']==p.screen_ok
        if cfg==Scenario():
            t=b['F']
            for field in ('day','j','buy','trigger_day'):
                assert np.array_equal(t[field],p.screen_book[field])
            common=(t['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x'):
                assert np.array_equal(t[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entries


def gap(p,r):
    if r['sell']<54:
        return 0
    i,j=int(r['day'])+p.first+1,r['j']
    first=next(z for z in p.open[i,j] if isfinite(z))
    v=(Fraction(str(first))-Fraction(str(r['mark'])))*int(r['q'])
    return integer(v) if v>=0 else -integer(-v)


def check(p,key,books,t):
    lag=int(key in 'LMN')
    records={s:np.zeros((2,6),np.int64) for s in BANDS}
    times=np.zeros((5,2),int)
    amount=np.zeros((7,2),np.int64)
    state=np.zeros((3,2),int)
    crossed=np.zeros((2,3),int)
    control=dict(A='U',B='V',C='W').get(key,'T')
    money={name:[0,0] for name in ('ends','weekday')}
    for a,b,w in zip(books[key],books['T'],books[control]):
        d,j=int(a['trigger_day']),int(a['j'])
        assert (d,j)==(b['day'],b['j'])==(w['trigger_day'],w['j'])
        i=d+p.first
        side=int(d>=p.split)
        shifted=a['day']>d
        use=np.array([1,a['q']>0,a['q']>0 and b['q']>0])
        if p.days[a['day']].year!=p.days[d].year:
            crossed[0]+=use
        if int(a['day']>=p.split)!=side:
            crossed[1]+=use
        times[:,side]+=[a['early_due']>=51,a['early_miss'],shifted,shifted and a['q']>0,
                        shifted and a['q']>0 and b['q']==0]
        if key not in 'ABCLMN':
            continue
        band=p.labels[i,lag]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and (a['sell']!=b['sell'] or a['buy']!=b['buy'])
        if band.startswith('end') or band=='weekday':
            money['weekday' if band=='weekday' else 'ends'][side]+=int(w['net'])-int(b['net'])
        if band.startswith('end'):
            x,y=gap(p,a),gap(p,b)
            if a['q'] and not shifted and a['sell']<54:
                amount[0,side]+=1
                amount[1,side]+=int(a['net'])
            amount[2:,side]+=[max(0,-int(b['net']))-max(0,-int(a['net'])),x-y,
                              max(0,-y)-max(0,-x),y,min(0,y)]
            state[:,side]+=[a['status']=='filter',a['q']==0 and a['status']!='filter',
                            (p.calendar[i+1]-p.calendar[i]).days>7]
        else:
            assert np.array_equal(a,b)
        records[band][side]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
    assert np.array_equal(times,[t[k] for k in ('planned','missed','delayed','next_filled','after_refusal')])
    assert np.array_equal(crossed,[t['years'],t['halves_crossed']])
    if key not in 'ABCLMN':
        return
    for name,r in records.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    total=records['end21']+records['end22']
    assert np.array_equal(total[:,1],t['updates']) and np.array_equal(total[:,5],t['switches'])
    assert np.array_equal(records['weekday'][:,1],t['ordinary'])
    if key in 'ABC':
        assert np.array_equal(total[:,0],t['reached']) and np.array_equal(total[:,4],t['held_dates'])
        assert np.array_equal(total[:,3]/100,t['own_available']) and np.array_equal(total[:,4],t['valid_count'])
        assert np.array_equal(amount[0],t['before_count'])
        assert np.array_equal(amount[1:]/100,[t[k] for k in ('before','risk','gap_diff','gap_loss',
                                                             'original_gap','original_down')])
        assert np.array_equal(state,[t[k] for k in ('fallback','other_miss','stale')])
        for h in (0,1):
            values=[]
            for name in money:
                labels=['weekday'] if name=='weekday' else ['end21','end22']
                count=sum(p.labels[i,0] in labels and int(i-p.first>=p.split)==h
                          for i in range(p.first,len(p.calendar)))
                assert count==t['week'][name]['days'][h]
                if name=='ends':
                    assert count==t['event_days'][h]
                assert money[name][h]/100==t['week'][name]['amount'][h]
                values.append(money[name][h]/max(1,count))
            assert abs((values[0]-values[1])/100-t['split_net'][h])<1.e-6
            assert bool(t['split_count'][h])==all(t['week'][a]['days'][h] for a in money)
