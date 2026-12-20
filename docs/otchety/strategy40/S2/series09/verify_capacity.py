"""Reconcile each sale independently and mark the remaining shares only."""
from statistics import median
import numpy as np
from audit import integer,amount
from series08.verify_horizon import earliest_net
from .verify_prices import prepare,assignment,standard,close_hit


def endpoint(p,key,i,j,k,cfg):
    last=51+cfg.delay
    if key=='B':
        return max(range(last-5,last+1),key=lambda t:(np.isfinite(p.open[i-20:i,j,t]).sum(),t))
    if key=='A':
        prices=p.high if cfg.upper else p.low
        values={}
        for t in (last,k+3,k+6,last-1):
            history=[prices[d,j,t]*p.volume[d,j,t] for d in range(i-40,i)
                     if np.isfinite(prices[d,j,t]+p.close[d,j,53])]
            if len(history)<20:
                return last
            values[t]=median(history[-20:])
        return max(values,key=values.get)
    return last


def replay(a,funds,p,cfg,key,i,j,k,o,q,lot):
    finish=endpoint(p,key,i,j,k,cfg)
    end=next((s for s in range(finish,53) if np.isfinite(p.open[i,j,s])),0)
    h=int(not end)
    assert a['early_due']==finish and a['early_miss']==bool(h) and a['route']=='market'
    if h:
        end=next(t for t in range(8,53) if np.isfinite(p.open[i+1,j,t]))
    assert a['due']==(62 if h else finish) and a['sell']==54*h+end
    assert a['status']==('carry' if h else 'recover')
    t=close_hit(p,i,j,k,a['center'])
    when=0
    if q>=2*lot:
        if key=='U':
            when=k+6
        if key=='C' and t in range(k,50):
            when=t+1+cfg.delay
    target=q//(lot*2)*lot if when else 0
    early=next((s for s in range(when,finish) if np.isfinite(p.open[i,j,s])),0) if when else 0
    share=target if early else 0
    assert (a['trim_target'],a['trim_due'],a['trim_sell'],a['trim_q'])==(target,when,early,share)
    assert a['trim_miss']==bool(when and not early) and bool(early)==a['trim_open_day']
    assert a['trim_price']==(p.open[i,j,early] if share else 0) and a['x']==p.open[i+h,j,end]
    purchase=amount(o,q,cfg.bp)
    debit,fee=integer(purchase),integer(purchase/2000)
    assert a['debit']==debit and a['fee_buy']==fee and debit+fee<=funds
    assert a['over_in']==(q*100>p.volume[i,j,k]*cfg.participation)
    gross=-amount(o,q,0)
    risk=0.
    credit=0
    units=np.zeros(h+1)
    proceeds=np.zeros(h+1,np.int64)
    for n,day,s,label in [(share,0,early,'trim'),(q-share,h,end,'end')]:
        v=p.open[i+day,j,s] if n else 0.
        gross+=amount(v,n,0)
        out=amount(v,n,-cfg.bp)
        cash,cost=integer(out),integer(out/2000)
        credit+=cash
        fee+=cost
        proceeds[day]+=cash-cost
        assert a[label+'_pressure']==bool(n and n*100>p.volume[i+day,j,s]*cfg.participation)
        if label=='trim':
            assert a['trim_credit']==cash and a['trim_fee']==cost
        else:
            assert a['fee_final']==cost
        if n:
            risk+=debit*n/q*(p.market[i+day,s,0]/p.market[i,k,0]-1)
        bars=np.isfinite(p.open[i,j,k:54 if day else s]).sum()
        assert a['trim_bars' if label=='trim' else 'bars']==bars
        units[0]+=n*bars
        if day:
            units[1]+=n*np.isfinite(p.open[i+1,j,:s]).sum()
    assert a['over_out']==(a['trim_pressure'] or a['end_pressure'])
    assert a['gross']==(1 if gross>=0 else -1)*integer(abs(gross))
    assert a['fee']==fee and a['credit']==credit
    if h:
        mark=next(v for v in reversed(p.close[i,j]) if np.isfinite(v))
        assert mark==a['mark']==a['marks'][0]
        proceeds[0]+=integer(amount(mark,q-share,0))
        proceeds[1]-=integer(amount(mark,q-share,0))
    else:
        assert not a['mark']
    proceeds[0]-=debit+integer(purchase/2000)
    assert a['net']==proceeds.sum() and a['next_net']==proceeds[1:].sum()
    assert np.array_equal(a['future_net'][:h],proceeds[1:]) and not a['future_net'][h:].any()
    assert a['next_bars']==a['future_bars'][0]==(units[1]/(q-share) if h else 0)
    assert not a['future_bars'][h:].any() and not a['marks'][h:].any()
    count=np.isfinite(p.open[i:i+h+1,j]).sum(1)
    return proceeds,units/count/q*debit/cfg.reserve,proceeds.sum()-risk


def verify408(p,sig):
    entries=prepare(p,sig,dict.fromkeys('ABCTU',assignment(p,standard)),None)
    p.special_replay=replay
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for key,x in b.items():
            first=earliest_net(x,p.split)-earliest_net(b['U'],p.split)
            assert v[key]['mixture']==[first/100,(x['net'].sum()-b['U']['net'].sum()-first)/100]
            assert v[key]['pressure']==sum(int(a['end_pressure'])+int(a['trim_pressure']) for a in x)
            diff=np.zeros((2,3),np.int64)
            for a,t in zip(x,b['T']):
                for tag in ('day','j','buy','debit','q','o','posted','guard','fee_buy'):
                    assert a[tag]==t[tag]
                if not a['q']:
                    assert all(not a[f] for f in x.dtype.names if f.startswith(('trim_','fee_')))
                change=a['net']-t['net']
                clean=not (a['over_in'] or a['over_out'] or t['over_out'])
                diff[int(a['day']>=p.split)]+=[int(bool(a['trim_sell']) or a['sell']!=t['sell']),change,
                                               change if clean else 0]
            assert np.array_equal(diff/[1,100,100],v[key]['changed'])
    p.prove_pairs=prove
    return entries


def verify409(p,sig):
    from .verify_prices import usual
    from series07.verify_final import flow_check
    from k12dev import NAMES
    from rules81 import SECTORS
    h=assignment(p,standard)
    entry=prepare(p,sig,dict(dict.fromkeys('ABCT',h),W=usual(p)),lambda p,k,i,j,b,t,cfg:b+6)
    old=p.prove_pairs
    def snapshot(b,cfg):
        sizes={}
        for k,x in b.items():
            first=x['day'].astype(np.int64)*54+x['buy']
            end=x['day'].astype(np.int64)*54+x['sell']
            for row in x:
                d,j=int(row['day']),int(row['j'])
                if k=='W':
                    sizes[k,d,j]=1.
                    continue
                now=d*54+entry[k][d,j]
                peers=np.flatnonzero((first-cfg.delay)==now)
                active={int(n) for n in x['j'][(first<now)&(end>=now)&(x['q']>0)]}
                assert active=={n for n in range(17) if int(row['occupied'])>>n&1}
                names=next(({NAMES.index(m) for m in g.split()} for g in SECTORS if NAMES[j] in g.split()),{j})
                assert row['cohort']==len(peers)
                t=entry[k][d,j]
                ids=x['j'][peers]
                rank=sorted((p.close[p.first+d,n,t-1]/sig[k+'reference'][d,n],n) for n in ids if n in names)
                assert row['leader']==rank[0][1]
                sizes[k,d,j]=dict(A=float(rank[0][1]==j),B=1./len(peers),C=float(names.isdisjoint(active)),T=1.)[k]
        p.check_weight=lambda k,d,j,prior:sizes[k,d,j]
    def prove(b,v,cfg):
        old(b,v,cfg)
        y=b['T']
        for k in 'ABC':
            x=b[k]
            assert np.all(x['q']<=y['q'])
            diff=np.zeros(2,int)
            for a,r in zip(x,y):
                assert a['known_at']==r['known_at'] and a['j']==r['j']
                diff[int(a['day']>=p.split)]+=int(r['q']!=a['q'])
                if a['q']:
                    assert all(a[t]==r[t] for t in ('buy','sell','o','x'))
            assert np.array_equal(v[k]['changes'],diff)
            assert v[k]['empty']==sum(not r['q'] and a['effective']<1 for a,r in zip(x,y))
            for z in 'TW':
                flow_check(p,x,b[z],v[k][z],cfg)
    p.snapshot,p.prove_pairs=snapshot,prove
    return entry


def verify410(p,sig):
    from series07.verify_final import flow_check
    h=assignment(p,standard)
    entry=prepare(p,sig,dict.fromkeys('ABCTU',h),lambda p,k,i,j,b,t,cfg:b+6,all_days=True)
    old=p.prove_pairs
    def calendar(b,cfg,masks):
        p.mapped={}
        for k,r in b.items():
            pos={(int(a['day']),int(a['j'])):a for a in r}
            code=p.mapped[k]=np.zeros_like(entry[k])
            prior=np.full_like(code,-1)
            for j in range(17):
                paid=None
                release=-1
                for day in np.flatnonzero(sig[k+'signal'][:,j]):
                    d=int(day)
                    t=entry[k][d,j]
                    if paid is not None:
                        prior[d,j]=paid['day']
                    if release>=d:
                        code[d,j]=2
                        continue
                    accept=True
                    if paid is not None:
                        date=int(paid['day'])
                        i=p.first+date
                        if k=='A' and d==date+int(paid['sell'])//54+1:
                            accept=any(p.close[i+s//54,j,s%54]>=paid['center']
                                       for s in range(paid['buy'],paid['sell']))
                        if k=='B':
                            accept=any(p.close[i+s//54,j,s%54]>paid['roof']
                                       for s in range(paid['buy'],54*(d-date)+t))
                        if k=='C':
                            def values(d):
                                s=entry[k][d,j]
                                return sorted(p.market[p.first+d,z,3] for z in range(s-9,s-3))
                            a,y=values(date),values(d)
                            centre=(y[2]+y[3])/2
                            accept=np.isfinite(a+y).all() and not a[0]<=centre<=a[-1]
                    if not accept:
                        code[d,j]=3
                        continue
                    code[d,j]=1
                    x=pos[d,j]
                    if x['q']:
                        paid=x
                    release=d+int(k=='T' or x['sell']>=54)
                    assert x['previous']==prior[d,j] and x['release']==release
            assert np.array_equal(code,masks[k+'_reason'])
            assert np.array_equal(prior,masks[k+'_previous'])
            assert np.array_equal(code==1,masks[k+'_accepted'])
            assert np.array_equal(np.argwhere(code==1),np.column_stack((r['day'],r['j'])))
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            x=b[k]
            assert np.array_equal(np.bincount(p.mapped[k].ravel(),minlength=4),v[k]['orders'])
            for ref in 'UT':
                flow_check(p,x,b[ref],v[k][ref],cfg)
                early=earliest_net(x,p.split)-earliest_net(b[ref],p.split)
                assert [early/100,(x['net'].sum()-b[ref]['net'].sum()-early)/100]==v[k][ref]['cash']
            z=np.zeros((2,2),np.int64)
            for a in b['U']:
                if a['q'] and p.mapped[k][a['day'],a['j']]==3:
                    z[int(a['day']>=p.split)]+=[1,a['net']]
            assert np.array_equal(z/[1,100],v[k]['declined'])
    p.calendar_proof,p.prove_pairs=calendar,prove
    p.reschedule=lambda k,b,cfg,funds,sig:(dict(sig,**{k+'signal':p.mapped[k]==1}),entry[k])
    return entry


def verify411(p,sig):
    from .verify_select import with_timing,validate
    event={k:np.zeros(p.present.shape[:2],int) for k in 'ABCT'}
    for t in range(43,9,-3):
        for i,j in zip(*np.where(standard(p,t))):
            event['T'][i,j]=t
            if i<20:
                continue
            q=[p.low[m,j,t]*p.volume[m,j,t] for m in range(i-20,i) if np.isfinite(p.close[m,j,53])]
            if len(q)<20 or not np.isfinite(q).all():
                continue
            group=[sorted(q[z:z+5])[2] for z in range(0,20,5)]
            low=min(p.close[i,j,t-9:t-3])
            if min(group)*2>=max(group):
                event['A'][i,j]=t
            if q[18]<median(q[:18])<q[19]:
                event['B'][i,j]=t
            if q[19]<median(q[:19]) and p.close[i,j,t-1]*(1005*10028)<=low*10**7:
                event['C'][i,j]=t
    entry=with_timing(p,validate(p,sig,event),'T','ABC')
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        time,net={},{}
        for k in 'ABCT':
            rows=b[k]
            first=earliest_net(rows,p.split)
            net[k]=first,rows['net'].sum()-first
            length=time[k]=[0.,0.]
            for a in rows[rows['q']>0]:
                d,j=int(a['day']),a['j']
                for s in range(1+int(a['sell'])//54):
                    n=a['bars'] if not s else a['next_bars']
                    length[int(d+s>=p.split)]+=a['debit']*n/p.nbars[d+s+p.first,j]/cfg.reserve
        for k in 'ABC':
            for n in range(2):
                x,y=time[k][n],time['T'][n]
                value=0 if not x*y else (net[k][n]/x-net['T'][n]/y)*min(x,y)/100
                assert abs(v[k]['loaded'][n]-value)<1.e-6
    p.prove_pairs=prove
    return entry
