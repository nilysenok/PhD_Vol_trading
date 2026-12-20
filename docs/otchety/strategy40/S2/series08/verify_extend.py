"""Independent short and long calendars, including inactive periods."""
import numpy as np
from series04.verify import reserve
from series07.verify_sales import compare
from series07.verify_final import protected_fill
from series07.verify_prior import cash330
from series07.verify_late import pressure
from .verify_fixed import outside
from .verify_horizon import earliest_net


def extension(p,sig,src,slot,short,long,choice,keys='ABCTUX'):
    fast,ref,move,scale=src
    slow=reserve(p,fast,long)
    entries={}
    for k in keys:
        use=fast if k=='X' else slow
        accepted=use&np.isfinite(p.close[:,:,slot-1])
        for name,val in [('reference',ref),('shock',move),('scale',scale)]:
            assert np.allclose(sig[k+name],val[p.first:],rtol=0,atol=1.e-12,equal_nan=True)
        for f,v in [('accept',accepted),('signal',use)]:
            assert np.array_equal(sig[k+f],v[p.first:])
        assert np.all(sig[k+'anchor']==(short if k=='X' else long)*54+8)
        assert np.all(sig[k+'target']==np.inf) and np.all(sig[k+'weight']==1)
        entries[k]=np.where(use,slot,2)[p.first:]
    def expected(k,i,j,o,q,cost,cfg,limit):
        if k=='U':
            return 54*long+8
        return 54*(short if k in 'XT' else choice(k,i,j,cfg))+8
    p.expected=expected
    p.submitted=lambda *args:protected_fill(*args,p)
    def prove(b,v,cfg):
        for k,r in b.items():
            assert np.all(r['release']==r['day']+(short if k=='X' else long))
            if slot==2:
                assert np.all(r['nday']==r['day']-1)
        compare(p,b['U'],b['T'],v['U'])
        outside(p,b['T'],b['X'],v['T']['missed'])
        for z in 'ABCTU':
            split_missed(p,b[z],b['X'],slot,long,v[z]['omitted_at_order'])
        for k in 'ABC':
            x=b[k]
            compare(p,x,b['T'],v[k])
            compare(p,x,b['U'],v[k]['full'])
            cash330(p,x,b['T'],v[k])
            early=earliest_net(x,p.split)-earliest_net(b['X'],p.split)
            assert v[k]['frequent']==[early/100,(sum(x['net'])-sum(b['X']['net'])-early)/100]
            costs=np.zeros(2)
            for a,c in zip(x,b['T']):
                d=int(a['day'])
                assert a['sell']>=c['sell']
                for z in range(int(c['sell'])//54+1,int(a['sell'])//54+1):
                    costs[int(d>=p.split)]-=a['debit']*p.rf[d+z]/100
            assert np.allclose(costs,v[k]['savings'],atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entries


def verify354(p,sig):
    from series03.verify_orders import recovery
    z,s,u,typical=recovery(p)
    shock=np.logical_or.reduce([pressure(p,t-3,t) for t in range(10,44,3)])
    def choice(k,i,j,cfg):
        start=p.market[i,45,3]
        tomorrow=p.market[i+1,1,3]
        if k=='A':
            return 6 if p.close[i+1,j,1]*start<typical[i,j]*tomorrow else 1
        if k=='B':
            if not start>tomorrow:
                return 1
            for day in range(i+2,i+6):
                if p.market[day-1,1,3]<p.market[day,1,3]:
                    return day-i
            return 6
        return 6 if shock[i,j] else 1
    return extension(p,sig,(u,p.close[:,:,45],z,s),46,1,6,choice)


def split_missed(p,r,x,slot,horizon,t):
    counts={a:[[0,0],[0,0]] for a in ('edge','held','closed','empty')}
    for a in x[x['q']>0]:
        d,j=int(a['day']),a['j']
        rows=r[(r['j']==j)&(r['day']<=d)]
        if len(rows) and rows[-1]['day']==d:
            continue
        if d>=len(p.days)-horizon:
            key='edge'
        else:
            recent=rows[-1]
            assert d<=recent['release']
            end=54*int(recent['day'])+int(recent['sell'])
            key='held' if end>=54*d+slot else 'closed'
            if not recent['q']:
                key='empty'
        pair=counts[key][int(d>=p.split)]
        pair[0]+=1
        pair[1]+=int(a['net'])
    for k,pairs in counts.items():
        assert t[k]==[[n,c/100] for n,c in pairs]


def verify355(p,sig):
    from series05.verify_loss import hits
    from series06.verify_pause import original_group
    x,s,e=hits(p)
    prior=original_group(p,e)
    def lag(z):
        v=np.roll(z,1,0)
        v[0]=np.nan
        return v
    src=e,lag(p.close[:,:,45]),lag(x),lag(s)
    entries=extension(p,sig,src,2,4,8,None,'ABCTUVX')
    old=p.prove_pairs
    strikes=[pressure(p,h-3,h) for h in range(10,44,3)]
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert i>=p.first+1 and entries[k][i-p.first,j]+cfg.delay<7
        if k=='C':
            ref=p.close[i-2,j,45]
            for t in range(i+4,i+8):
                if ref<=p.close[t,j,45]:
                    return (t-i)*54+46
            return 440
        if k=='B':
            for t in range(i,i+4):
                if not np.all(np.isfinite(p.close[t,j,7:43])) or any(v[t,j] for v in strikes):
                    return 224
            return 440
        extend=k=='U' or k=='V' and prior[i,j] or k=='A' and p.close[i+4,j,0]>p.close[i+4,j,1]
        return 440 if extend else 224
    p.expected=expected
    def prove(b,v,cfg):
        old(b,v,cfg)
        y=b['V']
        original=y['sell']>b['T']['sell']
        assert np.array_equal(original,prior[p.first+y['day'],y['j']]&(y['q']>0))
        compare(p,y,b['T'],v['V'])
        split_missed(p,y,b['X'],2,8,v['V']['omitted_at_order'])
        for k in 'ABC':
            compare(p,b[k],y,v[k]['alternative'])
            for label,m in [('previous',original),('outside',~original)]:
                compare(p,b[k][m],b['T'][m],v[k][label])
    p.prove_pairs=prove
    return entries


def verify356(p,sig):
    from check_signals import robust
    from series05.verify_loss import previous
    from series07.verify_wait import base,protect
    daytime=base(p)
    x=protect(p,sig,daytime,'X',lambda k,i,j,h:(h,True),{})
    del p.proof
    y=p.close[:,:,50]
    z=np.log(y/np.roll(y,1,0))
    z[0]=np.nan
    dates=reserve(p,pressure(p,49,51)&previous(p),4)
    other=dict(sig)
    for name,val in sig.items():
        if name.startswith('R'):
            other['X'+name[1:]]=val
    entries=extension(p,other,(dates,y,z,robust(z)),51,4,8,None)
    entries['R']=entries.pop('X')
    entries.update(x)
    prior=p.prove_pairs
    def snapshot(b,cfg):
        p.seen={j:[] for j in range(17)}
        for a in b['X']:
            assert a['release']==a['day']+4 and a['source_day']==-1
            if a['q']:
                start=54*int(a['day'])
                p.seen[a['j']].append((start+int(a['buy']),start+int(a['sell'])))
    def origin(k,d,j):
        boundary=54*int(d)+(51 if k=='A' else 224)
        if k=='C':
            return next((a//54 for a,b in p.seen[j] if d<a//54<d+4),-1)
        return next((a//54 for a,b in p.seen[j] if a<boundary and b>=boundary),-1)
    def expected(k,i,j,o,q,cost,cfg,limit):
        if k in 'XRT':
            return 224
        if k=='U':
            return 440
        t=origin(k,i-p.first,j)
        if k!='C':
            return 440 if (k=='B')==(t>=0) else 224
        if t>=0:
            when=t+p.first
            mark=p.open[when,j,daytime[1][when,j]-3]
            if mark>p.close[i+4,j,1]:
                for h in range(i+5,i+8):
                    if mark<=p.close[h,j,1]:
                        return (h-i)*54+8
                return 440
        return 224
    p.snapshot,p.expected=snapshot,expected
    def prove(b,v,cfg):
        prior({k:b['R' if k=='X' else k] for k in 'ABCTUX'},v,cfg)
        for k in 'ABCTUR':
            stats={label:np.zeros((2,2),np.int64) for label in ('active','future','free','sold','other')}
            for r in b[k]:
                d,j=int(r['day']),r['j']
                assert r['source_day']==(origin(k,d,j) if k in 'ABC' and r['q'] else -1)
                if not r['q']:
                    continue
                start=d*54+int(r['buy'])
                end=d*54+int(r['sell'])
                first=min((a for a,t in p.seen[j] if max(a,start)<min(t,end)),default=end)
                status='free' if first==end else 'active' if first<start else 'future'
                sold=any(t//54==d and t%54<51 for a,t in p.seen[j])
                for name in (status,'sold' if sold else 'other'):
                    stats[name][int(d>=p.split)]+=[1,r['net']]
            for name,data in stats.items():
                assert v[k]['intersection'][name]==[[n,z/100] for n,z in data]
    p.prove_pairs=prove
    return entries


def verify357(p,sig):
    from .verify_horizon import verify
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        t=i-p.first+4
        if k=='C':
            first=p.days[t].date()
            ordinals=(first.fromordinal(day) for day in range(first.toordinal()+1,first.toordinal()+8))
            return 440 if [a.month for a in ordinals if a.isoweekday()<6][3]==first.month else 224
        for h in range(t if k=='A' else t+1,t+4):
            when=p.days[h].date()
            if k=='A' and when.isoweekday()==5 or (k=='B' and when.isoweekday()==1
                and when.toordinal()-p.days[h-1].date().toordinal()==3):
                return (h-t+4)*54+8
        return 440
    entries=verify(p,sig,decision,True)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k,r in b.items():
            totals=np.zeros((2,5))
            gaps={}
            mismatch=0
            for x in r[r['q']>0]:
                d=int(x['day'])
                h=int(x['sell'])//54
                for a in range(d+1,d+h+1):
                    gap=(p.days[a]-p.days[a-1]).days
                    amount=p.rf[a]*x['debit']/100
                    totals[int(d>=p.split)]+=[gap,int(gap>2),gap if gap>2 else 0,amount,amount if gap>2 else 0]
                if k=='A' and h<8 and x['nday']<0:
                    key=str((p.days[d+h+1]-p.days[d+h]).days)
                    gaps[key]=gaps.get(key,0)+1
                if k=='C' and x['nday']<0:
                    mismatch+=int((h==4)==(p.days[d+4].strftime('%Y%m')==p.days[d+8].strftime('%Y%m')))
            assert np.allclose(v[k]['calendar'],totals,atol=1.e-6,rtol=0)
            assert v[k]['miss']==mismatch and v[k]['following']==gaps
    p.prove_pairs=prove
    return entries
