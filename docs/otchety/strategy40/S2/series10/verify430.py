"""Second implementation from announcement intervals, indexed half hours and exact cash."""
from datetime import timedelta
from math import log,isfinite
from statistics import median
import numpy as np
from book import Scenario
from series04.verify import settled,reserve
from series05.verify import split_replay
from series07.verify_wait import protect,confirm
from series07.verify_final import flow_check
from .verify_metal import delay_proof
from .after_model import verify_screen
from .rules430 import BOOKS,CONTRASTS,BANDS


from .verify429 import reconstruct
from k12dev import NAMES


def origin(p):
    z=np.log(p.close[:,:,3]/p.open[:,:,1])
    ok=np.isfinite(p.close[:,:,1:4]).all(2)
    selected=reserve(p,ok&(np.round(z,10)<=-.0014),1)
    raw=[np.where(selected,v,np.nan) for v in (p.open[:,:,1],z,.0014)]
    return selected,np.where(selected,4,2),raw


def features(p,i,j,h,lag):
    assert h==23
    d=p.calendar[i].date()
    def change(a,b):
        return log(a/b) if isfinite(a+b) else float('nan')
    peers=[change(p.close[i,t,h-1],p.open[i,t,h-1]) for t in range(17)
           if t!=j and isfinite(p.close[i,t,h-1])]
    last=p.close[i,j,h-1]
    y=(change(last,p.close[i,j,3]),change(last,p.open[i,j,h-1]),
       change(p.market[i,h-1,3],p.market[i,h-1,0]),median(peers) if peers else float('nan'))
    band=p.labels[i,lag]
    old=(p.raw[2][1][i,j],*[u if isfinite(u) else 0. for u in y],*[not isfinite(u) for u in y],
         *(d.isoweekday()==u for u in range(1,6)),d.day,d.month,
         (d+timedelta(days=3)).month!=d.month,band!='unknown')
    return old,(band in ('meeting_fri','meeting_else'),)


def analyze(p,folder):
    p.raw=origin(p)
    verify_screen(p,folder,features)


def follow(p):
    groups=[[NAMES.index(t) for t in group.split()] for group in
            ('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM')]
    memory={}
    assigned={}
    for i,j in zip(*np.where(p.raw[0])):
        if i not in memory:
            memory[i]={}
            for h in (23,26,29):
                move={}
                for a in range(17):
                    if np.isfinite(p.close[i,a,h:h+3]).all():
                        move[a]=round(log(p.close[i,a,h+2]/p.open[i,a,h]),10)<=-.0014
                valid=[]
                for no,group in enumerate(groups):
                    ratio=[]
                    for a in group:
                        def turnover(t):
                            q=p.close[t,a,h:h+3]*p.volume[t,a,h:h+3]
                            return float(sum(q))
                        if a not in move:
                            break
                        old=[turnover(t) for t in range(max(i-40,0),i)]
                        history=[v for v in old if isfinite(v)][-20:]
                        if len(history)<20 or median(history)<=0:
                            break
                        ratio.append(turnover(i)/median(history))
                    if len(ratio)==len(group):
                        valid.append((no,.5<=round(median(ratio),10)<=2.))
                memory[i][h]=move,valid
        price=liquid=0
        for h,(move,g) in memory[i].items():
            if h==23:
                others=[v for a,v in move.items() if a!=j]
                drop=(np.isfinite(p.market[i,23:26,3]).all() and
                      round(log(p.market[i,25,3]/p.market[i,23,0]),10)<=-.0014
                      and len(others)>=8 and sum(others)*2>len(others))
            if not price and move.get(j):
                price=h+3
            normal=[v for a,v in g if j not in groups[a]]
            if not liquid and len(normal)>=2 and 2*sum(normal)>len(normal):
                liquid=h+3
        assigned[i,j]=price,liquid,drop
    return assigned


def verify430(p,sig):
    p.follow=follow(p)
    def applies(key,i):
        if key in 'UVWF':
            return True
        if key in 'PQR':
            return p.calendar[i].isoweekday()==5
        return key!='T' and p.labels[i,int(key in ('L','M','N'))].startswith('meeting_')
    def choice(key,i,j,h):
        if not applies(key,i) or key in 'BMVQJ':
            return h,True
        if key in 'FH':
            return 23,True
        if key in 'KGI':
            return 26+3*'KGI'.index(key),True
        position=p.follow[i,j][int(key in ('C','W','N','R'))]
        return position or 32,bool(position)
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    for key in BOOKS:
        assert np.array_equal(entry[key],sig[key+'entry'])
    def attempted(key,i,j,o,q,cfg):
        p.quick=45
        if applies(key,i) and (key=='J' or key in 'BMVQ' and p.follow[i,j][2]):
            assert p.raw[1][i,j]+cfg.delay<23
            p.quick=26
        return True
    p.attempted=attempted
    def expected(key,i,j,o,q,cost,cfg,limit):
        assert q and limit==224
        return 62
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'F',cfg,entry['F'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            (confirm if k in 'ACLNUWPRFHKGI' else flow_check)(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in BOOKS:
            check(p,k,b,v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        if cfg==Scenario():
            y=b['F']
            for field in ('day','j','buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def check(p,key,books,t):
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changes=[set(),set()]
    ordinary=[set(),set()]
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    reached=[set(),set()]
    actual=[set(),set()]
    counts=np.zeros((6,2),int)
    times=np.zeros((4,2),int)
    before=np.zeros((3,2),np.int64)
    control=dict(A='U',B='V',C='W').get(key,'T')
    money={name:[0,0] for name in ('meeting_fri','friday')}
    for a,b,w in zip(books[key],books['T'],books[control]):
        d,j=int(a['day']),int(a['j'])
        assert (d,j)==(b['day'],b['j'])==(w['day'],w['j'])
        i=d+p.first
        side=int(d>=p.split)
        if a['q']:
            times[:,side]+=[a['early_due']<=27,a['sell']>=54,
                            a['early_due']<=27 and a['sell']>a['early_due'],a['buy']>=23]
            if a['sell']<54:
                for col in ('mark','next_net','next_bars','marks','future_net','future_bars'):
                    assert not np.any(a[col])
        if key not in 'ABCLMN':
            continue
        band=p.labels[i,lag]
        changed=bool(a['q'])!=bool(b['q']) or bool(a['q']) and (a['sell']!=b['sell'] or a['buy']!=b['buy'])
        if band in money:
            money[band][side]+=int(w['net'])-int(b['net'])
        if band.startswith('meeting_'):
            reached[side].add(i)
            if a['q']:
                actual[side].add(i)
            if key in 'AC':
                h=p.follow[i,j][int(key=='C')]
                counts[(0,26,29,32).index(h),side]+=1
                if h and not a['q']:
                    counts[4+int(a['status']!='filter'),side]+=1
            if b['q']:
                dates[side].add(i)
            if changed:
                changes[side].add(i)
            if a['q'] and a['sell']<45:
                before[0,side]+=1
                before[1,side]+=int(a['net'])
            before[2,side]+=max(0,-int(b['net']))-max(0,-int(a['net']))
        else:
            assert np.array_equal(a,b)
            if b['q'] and band=='friday':
                ordinary[side].add(i)
        bands[band][side]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),int(changed)]
    assert np.array_equal(times,[t[k] for k in ('early','missed','crossing','delayed')])
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    for name,group in [('updates',dates),('switches',changes),('ordinary',ordinary)]:
        assert list(map(len,group))==t[name]
    if key in 'ABC':
        assert list(map(len,reached))==t['reached']
        assert list(map(len,actual))==t['held_dates']
        if key!='B':
            assert np.array_equal(counts[:4],t['triggers'])
            assert np.array_equal(counts[4:],(t['unavailable'],t['rejected']))
        for part in (0,1):
            assert sum(p.labels[i,0].startswith('meeting_') and int(i-p.first>=p.split)==part
                       for i in range(p.first,len(p.calendar)))==t['event_days'][part]
        total=bands['meeting_fri']+bands['meeting_else']
        assert np.array_equal(total[:,3]/100,t['own_available']) and np.array_equal(total[:,4],t['valid_count'])
        assert np.array_equal(before[0],t['before_count'])
        assert np.array_equal(before[1:]/100,[t['before'],t['risk']])
        for h in (0,1):
            values=[]
            for name in money:
                count=sum(p.labels[i,0]==name and int(i-p.first>=p.split)==h
                          for i in range(p.first,len(p.calendar)))
                assert count==t['friday'][name]['days'][h]
                assert money[name][h]/100==t['friday'][name]['amount'][h]
                values.append(money[name][h]/max(1,count))
            assert abs((values[0]-values[1])/100-t['split_net'][h])<1.e-6
            assert bool(t['split_count'][h])==all(t['friday'][a]['days'][h] for a in money)
