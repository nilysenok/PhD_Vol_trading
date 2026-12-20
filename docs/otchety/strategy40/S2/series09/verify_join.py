"""Rebuild ownership assignments and compare both the cash and time scales."""
import numpy as np
from series04.verify import reserve
from series05.verify_loss import hits
from series06.verify_pause import original_group
from series07.verify_final import protected_fill,flow_check
from series08.verify_horizon import earliest_net
from .verify_external import overlap
from .verify_prices import standard,assignment
from .verify_morning import clocks
from .verify_select import with_timing


def audit_entries(p,sig,src,ix,anchors,span=4):
    slots={}
    for k,idx in ix.items():
        active=idx>0
        hour=np.full(idx.shape,2)
        ref,shock,scale=[np.full(idx.shape,np.nan) for _ in range(3)]
        for i,j in zip(*np.where(active)):
            h,values=src[idx[i,j]]
            hour[i,j]=h if np.isscalar(h) else h[i,j]
            ref[i,j],shock[i,j],scale[i,j]=[z[i,j] for z in values]
        d=np.arange(len(idx))[:,None]-p.first
        eligible=active&np.isfinite(np.take_along_axis(p.close,(hour-1)[:,:,None],axis=2)[:,:,0])
        for name,value in dict(signal=active,accept=eligible,entry=hour,origin=idx,release=np.where(active,d+span,-1),
                               trigger_day=np.where(active,d-(idx==1),-1),anchor=anchors[k]).items():
            assert np.array_equal(sig[k+name],value[p.first:]),(k,name)
        for tag,values in zip(('reference','shock','scale'),(ref,shock,scale)):
            assert np.allclose(sig[k+tag],values[p.first:],equal_nan=True,rtol=0,atol=1.e-12),(k,tag)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        slots[k]=hour[p.first:]
    p.submitted=lambda *args:protected_fill(*args,p)
    return slots


def compare(p,b,v,cfg,sig,refs):
    net,time={},{}
    for k,x in b.items():
        d,j=x['day'],x['j']
        assert np.array_equal(x['known_at'],54*d.astype(np.int64)+sig[k+'entry'][d,j])
        for label in ('origin','trigger_day','release'):
            assert np.array_equal(x[label],sig[k+label][d,j])
        assert (d+x['sell']//54<=x['release']).all()
        assert not x['posted'][x['status']=='filter'].any()
        first=earliest_net(x,p.split)
        net[k]=first,x['net'].sum()-first
        length=time[k]=[0.,0.]
        for a in x[x['q']>0]:
            for h in range(1+int(a['sell'])//54):
                date=int(a['day'])+h
                bars=a['future_bars'][h-1] if h else a['bars']
                length[int(date>=p.split)]+=a['debit']*bars/p.nbars[p.first+date,a['j']]/cfg.reserve
    for k,other in refs.items():
        for key in other:
            z=v[k][key]
            flow_check(p,b[k],b[key],z,cfg)
            assert np.array_equal(z['overlap'],overlap(p,b[k],b[key]))
            for side in (0,1):
                m,n=time[k][side],time[key][side]
                t,w=net[k][side],net[key][side]
                assert z['cash'][side]==(t-w)/100
                assert abs(z['adjusted'][side]-(min(m,n)*(t/m-w/n)/100 if min(m,n)>0 else 0))<1.e-6
        for code,stats in v[k]['pieces'].items():
            a=np.zeros((2,2),np.int64)
            for x in b[k]:
                if x['q'] and x['origin']==int(code):
                    a[int(x['day']>=p.split)]+=[1,x['net']]
            assert np.array_equal(a/[1,100],stats)


def independent_m(p):
    z,s,m=hits(p)
    return m,original_group(p,m),(2,tuple(np.roll(x,1,0) for x in (p.close[:,:,45],z,s)))


def old_hour(p,h):
    line=np.sort(np.roll(p.close[:,:,47:53],1,0),axis=2)
    mid=(line[:,:,2]+line[:,:,3])/2
    close=np.take_along_axis(p.close,(h-1)[:,:,None],axis=2)[:,:,0]
    return mid,close-mid,line[:,:,-1]-line[:,:,0]


def verify413(p,sig):
    m,strong,first=independent_m(p)
    h=clocks(p)['T']
    loss=np.roll(assignment(p,standard)>0,1,0)
    ix,due={},{}
    for k in 'ABCTUVW':
        mask=reserve(p,m if k=='U' else h>0 if k=='W' else m|(h>0),4)
        ix[k]=np.where(mask,np.where(m&(k!='W'),1,3 if k in 'BV' else 2),0)
        due[k]=np.full(h.shape,62)
        if k not in 'TV':
            due[k][(ix[k]==1)&strong&(~loss if k=='C' else True)]=224
    ref=old_hour(p,h)
    slot=audit_entries(p,sig,{1:first,2:(h,ref),3:(h+1,ref)},ix,due)
    def prove(b,v,cfg):
        compare(p,b,v,cfg,sig,dict(A='TUW',B='AVUW',C='ATUW'))
        for k,r in zip('ABC','TAA'):
            count=np.zeros(2,int)
            joint=[0,0]
            for a,x in zip(b[k],b[r]):
                d,j=a['day'],a['j']
                assert x['day']==d and x['j']==j
                if a['q'] and m[p.first+d,j] and h[p.first+d,j]:
                    joint[0]+=1
                    joint[1]+=a['net']
                if not (a['q'] and x['q']):
                    continue
                count[int(d>=p.split)]+=int(a['buy']!=x['buy'] or a['sell']!=x['sell'])
            assert np.array_equal(count,v[k]['direct'])
            assert v[k]['simultaneous']==[joint[0],joint[1]/100]
    p.prove_pairs=prove
    return with_timing(p,slot,'A','B')


def streams(p):
    from series05.verify_loss import previous
    from series07.verify_late import pressure
    from .verify_prices import usual,basis
    h=clocks(p)['T']
    t=assignment(p,standard)
    def at(grid):
        values=[np.full(t.shape,np.nan) for _ in range(3)]
        for hour in range(10,44,3):
            use=(grid==hour)&np.isfinite(p.close[:,:,hour-9:hour-3]).all(2)
            low,mid,high,_,last=basis(p,hour)
            for x,v in zip(values,(mid,last-mid,high-low)):
                x[use]=v[use]
        return values
    w=usual(p)
    e=p.open[:,:,49]
    y=p.close[:,:,50]-e
    src={2:(h,old_hour(p,h)),5:(t,at(t)),6:(51,(e,y,abs(y))),7:(w,at(w))}
    return src,pressure(p,49,51)&previous(p)


def verify415(p,sig):
    src,late=streams(p)
    flags={n:reserve(p,src[n][0]>0,4) for n in (2,5,7)}
    flags[6]=reserve(p,late,4)
    indices={k:n*flags[n] for k,n in zip('ABCTUVW',[2,5,6,2,5,6,7])}
    due={k:np.where(v==6,224,62) for k,v in indices.items()}
    entry=audit_entries(p,sig,src,indices,due)
    def snapshot(b,cfg):
        index={k:{(int(a['day']),a['j']):a for a in r} for k,r in b.items()}
        def weight(k,d,j,prior):
            if k=='A':
                return int(not any((d-h,j) in index['V'] and index['V'][d-h,j]['q']>0 for h in range(1,5)))
            if k=='B':
                a=index['T'].get((d-1,j))
                return int(a is not None and a['posted']>0 and not a['q'] and a['status'] in ['no_open','guard'])
            if k=='C':
                for h in range(5):
                    a=index['U'].get((d-h,j))
                    if a is not None and (h or a['q']):
                        return 0
                t=src[5][0][p.first+d,j]
                y=p.close[p.first+d,j]
                return int(t>0 and y[50]<min(y[t-9:t-3]))
            return 1
        p.check_weight=weight
    p.snapshot=snapshot
    p.prove_pairs=lambda b,v,cfg:compare(p,b,v,cfg,sig,dict(A='TWV',B='UWT',C='VWU'))
    return entry


def verify416(p,sig):
    from series07.verify_wait import base
    src,late=streams(p)
    x,clock,values=base(p)
    m,strong,first=independent_m(p)
    src[1],src[4]=first,(clock,values)
    h=src[5][0]
    a=np.where(reserve(p,m|(h>0),4),np.where(m,1,5),0)
    b=np.zeros_like(a)
    for i,j in zip(*np.where(reserve(p,x|(h>0),4))):
        b[i,j]=5 if h[i,j]>0 and (not x[i,j] or h[i,j]<clock[i,j]) else 4
    c=6*reserve(p,late,4)
    ix=dict(A=a,T=a,B=b,U=b,C=c,V=c,M=m.astype(int),X=4*x,W=7*reserve(p,src[7][0]>0,4))
    due={k:np.full(m.shape,224) for k in ix}
    due['M']=np.where(m&~strong,62,224)
    due['A']=np.where((a==1)&strong,224,62)
    for k in 'TW':
        due[k].fill(62)
    entries=audit_entries(p,sig,src,ix,due)
    def expected(k,i,j,o,q,cost,cfg,limit):
        if k=='C':
            g,f=p.close[i+1,j,:2]
            return 224 if np.isfinite(g+f) and g>f else 62
        if k=='B' and b[i,j]==5:
            start=h[i,j]+cfg.delay
            mid=sig['Breference'][i-p.first,j]
            return next((62+(v//54)*54 for v in range(start,216)
                         if mid<=p.close[i+v//54,j,v%54]),224)
        return limit
    p.expected=expected
    def prove(b,v,cfg):
        compare(p,b,v,cfg,sig,dict(A='TWM',B='UWX',C='VW'))
        for k,r in zip('ABC','TUV'):
            count=[0,0]
            for a,x in zip(b[k],b[r]):
                assert (a['day'],a['j'],a['buy'])==(x['day'],x['j'],x['buy'])
                if a['q'] and x['q'] and a['sell']!=x['sell']:
                    count[int(a['day']>=p.split)]+=1
            assert count==v[k]['direct']
    p.prove_pairs=prove
    return entries


def minutes417(a):
    t=54*int(a['day'])
    return t+int(a['buy']),t+int(a['sell'])


def verify417(p,sig):
    from series07.verify_wait import base
    src,_=streams(p)
    x,clock,values=base(p)
    m,strong,first=independent_m(p)
    src[1],src[4]=first,(clock,values)
    short=5*reserve(p,src[5][0]>0,1)
    ix=dict(dict.fromkeys('ABCTUV',short),W=7*reserve(p,src[7][0]>0,1))
    slots=audit_entries(p,sig,src,ix,{k:np.full(m.shape,62) for k in ix},1)
    slots.update(audit_entries(p,sig,src,dict(X=4*x,M=m.astype(int)),
                 dict(M=np.where(m&~strong,62,224),X=np.full(m.shape,224))))
    def time(i,j,k,t):
        window=sorted(p.close[i,j,t-9:t-3])
        return next((s for s in range(k,51) if window[0]<=p.close[i,j,s]<=window[-1]),-1)
    def hits(k,i,j,cfg):
        t=int(slots[k][i-p.first,j])
        buy=t+cfg.delay
        own=time(i,j,buy,t)
        if k!='A':
            return own,own
        group=np.flatnonzero(slots['T'][i-p.first]==t)
        times=[time(i,n,buy,t) for n in group]
        return own,min((s for s in times if s>=0),default=-1)
    def attempt(k,i,j,o,q,cfg):
        if k in 'MXU':
            return False
        t=hits(k,i,j,cfg)[1] if k in 'ABC' else -1
        p.quick=t+1 if t>=0 else 51
        return k!='B' or t>=0
    def snapshot(b,cfg):
        held=np.zeros((len(p.days)*54,17),int)
        intervals=np.zeros_like(held,bool)
        for k,flag in [('M',1),('X',2)]:
            for a in b[k][b[k]['q']>0]:
                low,high=minutes417(a)
                held[low+1:high+1,a['j']]+=flag
                intervals[low:high,a['j']]=True
        p.intervals=intervals
        def weight(k,d,j,prior):
            return int(k not in 'CV' or not held[54*d+slots[k][d,j],j])
        p.check_weight=weight
        for k,x in b.items():
            assert np.array_equal(x['held'],held[x['known_at'],x['j']] if k in 'CV' else np.zeros(len(x)))
    def proof(b,v,cfg):
        compare(p,b,v,cfg,sig,dict(A='TW',B='UWA',C='VWAT'))
        for k,d in zip('ABC','TUV'):
            counts=np.zeros((2,3),int)
            z=np.zeros((2,3,2),np.int64)
            apart=np.zeros(2,np.int64)
            for x,y,t in zip(b[k],b[d],b['T']):
                day,j=int(x['day']),x['j']
                part=int(day>=p.split)
                assert (day,j)==(t['day'],t['j'])==(y['day'],y['j'])
                if x['held'] and t['q']:
                    counts[part,2]+=1
                if not x['q']:
                    continue
                own,first=hits(k,p.first+day,j,cfg)
                assert x['own']==own and x['trigger']==first
                moved=bool(y['q'] and y['sell']!=x['sell'])
                other=moved and first>=0 and first!=own
                counts[part,:2]+=[moved,other]
                z[part,0 if other else 1 if own>=0 else 2]+=[1,x['net']]
                low,high=minutes417(x)
                if not p.intervals[low:high,j].any():
                    apart[part]+=x['net']
            assert np.array_equal(counts,v[k]['counts'])
            assert np.array_equal(z/[1,100],v[k]['classes'])
            assert np.array_equal(apart/100,v[k]['apart'])
    p.snapshot,p.attempted,p.prove_pairs=snapshot,attempt,proof
    return slots
