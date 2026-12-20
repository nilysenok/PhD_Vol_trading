"""Reconstruct both annual and rolling clocks and align trades to the original decision."""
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
from series07.verify_final import protected_fill,flow_check
from .verify_metal import delay_proof
from .verify429 import reconstruct as russian
from .both_model import verify_screen
from .rules431 import BOOKS,CONTRASTS,BANDS


def hour(d):
    def sunday(month):
        day=date(d.year,month,1)
        return day+timedelta(days=(6-day.weekday())%7)
    return 21 if sunday(3)+timedelta(days=7)<=d<sunday(11) else 22


def reconstruct(p,views):
    russian(p,views['cbr'])
    p.domestic,p.labels,p.notice=p.labels,{},{}
    for lag in (0,1):
        p.notice[lag]=messages={}
        for i,d in enumerate(p.calendar.date):
            label='unknown'
            if i>=lag:
                clock=p.calendar[i-lag].date()
                if clock.year>=2015:
                    annual=[r for r in views['fomc'](clock) if r[2].year==d.year]
                    if annual:
                        assert len(annual)==8 and all((clock-a).days>1 and (r-l).days==1 for a,l,r in annual)
                        pub,={a for a,_,_ in annual}
                        messages[d]=pub.toordinal()
                        if d in {r for _,_,r in annual}:
                            label='end'+str(hour(d))
                        else:
                            label='weekday' if d.isoweekday() in (3,4) else 'other'
            p.labels[i,lag]=label


def strike(p,i,j,h):
    if all(isfinite(x) for x in p.close[i,j,h:h+3]):
        return log(p.close[i,j,h+2]/p.open[i,j,h])
    return float('nan')


def rank(p):
    rows=np.zeros(p.open.shape[:2],bool)
    values=[np.full(rows.shape,np.nan) for _ in range(3)]
    groups=[list(map(NAMES.index,n.split())) for n in
            ('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM')]
    protect={}
    last={}
    for i in range(p.first,len(p.calendar)-1):
        z=[strike(p,i,j,42) for j in range(17)]
        ready=[(round(v,10),j) for j,v in enumerate(z) if round(v,10)<=-.0014 and last.get(j,-10)<i-1]
        if ready:
            _,j=min(ready)
            rows[i,j]=True
            last[j]=i
            for field,value in zip(values,[p.open[i,j,42],z[j],.0014]):
                field[i,j]=value
            count=0
            for g in groups:
                if j not in g:
                    data=[strike(p,i,a,48) for a in g]
                    if all(map(isfinite,data)) and round(median(data),10)<=-.0014:
                        count+=1
            protect[i,j]=count>=2
    return rows,values,protect


def features(p,i,j,h,lag):
    assert h==45
    d=p.calendar[i].date()
    market=log(p.market[i,h-1,3]/p.market[i,h-3,0])
    peers=[strike(p,i,a,h-3) for a in range(17) if a!=j]
    observed=list(filter(isfinite,peers))
    c=p.domestic[i,lag]
    us=p.labels[i,lag]
    old=(p.raw[1][1][i,j],market if isfinite(market) else 0.,not isfinite(market),
         median(observed) if observed else 0.,not observed,*(d.isoweekday()==k for k in range(1,6)),
         d.day,d.month,(d+timedelta(days=3)).month!=d.month,c!='unknown',
         c in ('meeting_fri','meeting_else'),us!='unknown')
    return old,(us in ('end21','end22'),)


def analyze(p,folder):
    p.raw=rank(p)
    verify_screen(p,folder,features)


def verify431(p,sig):
    active,fields,protect=p.raw
    def applies(k,i):
        if k in ('U','V','W','F'):
            return True
        if k in ('P','Q','R'):
            return p.calendar[i].isoweekday() in (3,4)
        return k!='T' and p.labels[i,int(k in ('L','M','N'))].startswith('end')
    entries={}
    for k in BOOKS:
        ref=np.full(active.shape,-1,int)
        slot=np.full(active.shape,2)
        approved=np.zeros_like(active)
        limit=np.full(active.shape,224)
        values=[np.full(active.shape,np.nan) for _ in range(3)]
        for i,j in zip(*np.where(active)):
            wait=k in ('C','W','N','R','H','F') and applies(k,i)
            t=i+int(wait)
            h=4 if wait else 45
            assert ref[t,j]==-1
            slot[t,j]=h
            ref[t,j]=i-p.first
            limit[t,j]=224-54*int(wait)
            for x,y in zip(fields,values):
                y[t,j]=x[i,j]
            ok=isfinite(p.close[t,j,h-1])
            if wait:
                ok&=(p.calendar[t]-p.calendar[i]).days<=7
                ok&=k in ('H','F') or round(strike(p,t,j,1),10)<=-.0014
            approved[t,j]=ok
        entries[k]=slot[p.first:]
        for name,expected in [('entry',slot),('signal',ref>=0),('accept',approved),('anchor',limit),
                              ('trigger_day',ref)]:
            assert np.array_equal(sig[k+name],expected[p.first:])
        for name,field in zip(('reference','shock','scale'),values):
            assert np.allclose(sig[k+name],field[p.first:],atol=1.e-12,rtol=0,equal_nan=True)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
    def attempt(k,i,j,o,q,cfg):
        if entries[k][i-p.first,j]==4:
            p.quick=8
            return True
        p.quick=51
        return applies(k,i) and (k in 'ALUP' or k in 'BMVQ' and protect[i,j])
    def normal(k,i,j,o,q,cost,cfg,limit):
        assert limit==224
        return 62+cfg.delay
    p.attempted,p.expected=attempt,normal
    p.submitted=lambda *args:protected_fill(*args,p)
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entries['T'],wallet)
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
            if k in 'CNWRHF':
                confirm(p,aligned[k],aligned[d],dict(data,paired_raw=data['shared']),cfg)
            else:
                flow_check(p,aligned[k],aligned[d],data,cfg)
        for k in BOOKS:
            check(p,k,original,v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        if cfg==Scenario():
            t=b['T']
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
    state=np.zeros((5,2),int)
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
            state[:,side]+=[p.domestic[i,0].startswith('meeting'),p.domestic[i,0]=='unknown',
                            a['status']=='filter',a['q']==0 and a['status']!='filter',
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
        assert np.array_equal(state[:2],[t['also_cbr'],t['cbr_missing']])
        if key=='C':
            assert np.array_equal(state[2:],[t['fallback'],t['other_miss'],t['stale']])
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
