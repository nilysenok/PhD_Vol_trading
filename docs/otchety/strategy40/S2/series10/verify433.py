"""Second reversal calculation, counting statements, not observation days."""
import numpy as np
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect
from series07.verify_final import flow_check
from .verify_metal import delay_proof
from .reshuffle_check import reconstruct,analyze,applies,season
from .rules433 import BOOKS,CONTRASTS,BANDS,EXCLUDE


def verify433(p,sig):
    def choice(key,i,j,h):
        wide,strong,local=p.facts[i,j][-3:]
        take=key=='F' or wide
        if applies(p,key,i):
            if key in ['A','U','L','P','H','X'] and strong:
                take=False
            if key in ['B','V','M','Q','J','Y'] and local:
                take=True
        return h,take
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    def attempted(key,i,j,o,q,cfg):
        p.quick=51
        return key in ['C','W','N','R','K','Z'] and applies(p,key,i)
    p.attempted=attempted
    def expected(key,i,j,o,q,cost,cfg,limit):
        assert q and limit==224
        return 62+cfg.delay
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'F',cfg,entry['F'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            flow_check(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in BOOKS:
            check(p,k,b,v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
                if cfg==Scenario():
                    omissions(p,b[k],b['T'],v[k])
        if cfg==Scenario():
            y=b['F']
            for field in ('day','j','buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def omissions(p,x,t,v):
    def totals(rows):
        value=np.zeros(2,np.int64)
        excluded={k:np.zeros_like(value) for k in EXCLUDE}
        for r in rows[rows['q']>0]:
            d,j=int(r['day']),int(r['j'])
            e=p.sched[p.first+d,0][-1]
            for a,pay in ((d,r['net']-r['next_net']),(d+1,r['next_net'])):
                idx=int(a>=p.split)
                value[idx]+=pay
                if e:
                    excluded['issue'+str(e)][idx]+=pay
                excluded['stock'+str(j)][idx]+=pay
        return {k:value-m for k,m in excluded.items()}
    lhs,rhs=totals(x),totals(t)
    for k in EXCLUDE:
        assert np.array_equal(lhs[k]/100,v['omit'][k])
        assert np.array_equal((lhs[k]-rhs[k])/100,v['omit_delta'][k])


def check(p,key,b,v):
    t=b['T']
    x=b[key]
    flags=np.zeros((3,2),int)
    for row in x:
        side=int(row['day']>=p.split)
        flags[:,side]+=[row['early_due']>=51,row['early_miss'],row['q']>0 and row['sell']<54]
        if row['q'] and row['sell']<54:
            assert not any(np.any(row[k]) for k in ('mark','next_net','future_net','marks','future_bars'))
    assert np.array_equal(flags,[v[h] for h in ('early','missed','actual')])
    if key not in 'ABCLMN':
        return
    lag=int(key in 'LMN')
    names=('updates','switches','eligible_issues','asof','eligible_days','change_days')
    unique={name:[set(),set()] for name in names}
    calls=np.zeros(2,int)
    bands={k:np.zeros((2,6),np.int64) for k in BANDS}
    changes=np.zeros((2,3),np.int64)
    for first,old in zip(x,t):
        i=p.first+int(first['day'])
        assert first['day']==old['day'] and first['j']==old['j']
        current=p.labels[i,lag]
        code=p.sched[i,lag][0]
        side=int(first['day']>=p.split)
        changed=bool(first['q'])!=bool(old['q']) or bool(first['q']) and first['sell']!=old['sell']
        if code:
            changes[side,0]+=int(first['q']>0)
            changes[side,1]+=int(first['net'])
            if old['q']:
                unique['updates'][side].add(code)
        if applies(p,key,i):
            calls[side]+=1
            unique['eligible_issues'][side].add(code)
            unique['eligible_days'][side].add(i)
            if old['q']:
                unique['asof'][side].add(code)
            if changed:
                unique['switches'][side].add(code)
                unique['change_days'][side].add(i)
            changes[side,2]+=max(0,-int(old['net']))-max(0,-int(first['net']))
        else:
            assert np.array_equal(first,old)
        bands[current][side]+=[1,old['q']>0,old['net'],first['net'],first['q']>0,changed]
    assert np.array_equal(calls,v['calls'])
    for k,buckets in unique.items():
        assert list(map(len,buckets))==v[k]
    for name,q in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(q[:,i]/(100 if i in (2,3) else 1),v['bands'][name][col])
    if lag:
        return
    for i,k in enumerate(('valid_count','own_available','risk')):
        assert np.array_equal(changes[:,i]/(100 if i else 1),v[k])
    control=b[{'A':'U','B':'V','C':'W'}[key]]
    money={int(a['day']):int(a['net'])-int(y['net']) for a,y in zip(control,t)}
    for side in range(2):
        counter={name:[] for name in v['calendar']}
        for d,day in enumerate(p.days):
            if int(d>=p.split)!=side:
                continue
            h=p.first+d
            code=p.labels[h,0]
            bucket=('own' if applies(p,key,h) else 'empty_gap' if code=='empty' else
                    'cleaned_gap' if code=='cleaned' else 'season_gap' if code=='unknown' and season(day) else '')
            if bucket:
                counter[bucket].append(money.get(d,0))
        for name,group in counter.items():
            assert v['calendar'][name]['n'][side]==len(group)
            assert v['calendar'][name]['money'][side]==sum(group)/100
            if name=='own':
                continue
            a=counter['own']
            if a and group:
                assert abs((sum(a)/len(a)-sum(group)/len(group))/100-v[name][side])<1.e-6
            else:
                assert v[name][side] is None
