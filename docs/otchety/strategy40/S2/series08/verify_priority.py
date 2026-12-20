"""Rebuild eligible slots from three independent clocks and the previous actual order."""
import numpy as np
from series07.verify_wait import base,protect
from series07.verify_final import protected_fill,flow_check
from series07.verify_late import pressure
from series05.verify_loss import previous
from series03.verify_orders import up
from series04.verify import reserve
from .verify_horizon import earliest_net


def lost(p,m,r):
    a=r[r['q']>0]
    codes=m[a['day'],a['j']]
    return [[[int((part&(codes==i)).sum()),int(a['net'][part&(codes==i)].sum())/100]
             for i in range(8)] for part in (a['day']<p.split,a['day']>=p.split)]


def verify(p,sig,keys,pairs,policy):
    raw=base(p)
    ref=dict(sig)
    for k in keys:
        assert np.all(sig[k+'anchor']==(224 if k=='X' else 440))
        ref[k+'anchor']=sig['Xanchor']
    entries=protect(p,ref,raw,keys,lambda k,i,j,h:(h,True),{})
    p.submitted=lambda *args:protected_fill(*args,p)
    f=p.first
    n=reserve(p,up(p)[2],5)[f:]
    late=reserve(p,pressure(p,49,51)&previous(p),4)[f:]
    morning=p.close[f:,:,1]<np.minimum(p.close[f:,:,0],p.close[f-1:-1,:,45])
    with np.load(p.archive/'sources.npz') as data:
        for key,x in [('n',n),('morning',morning),('late',late)]:
            assert np.array_equal(data[key],x)
    def calendar(b,cfg,masks):
        p.decisions={}
        p.masks=masks
        for k,r in b.items():
            shape=n.shape
            origin=np.zeros(shape,int)
            reasons=np.zeros(shape,int)
            slots=np.full(shape,2)
            accepted=np.zeros(shape,bool)
            for j in range(shape[1]):
                prior=None
                idx=0
                orders=r[r['j']==j]
                candidates=np.flatnonzero(sig['Xsignal'][:,j]|late[:,j]|morning[:,j])
                for date in candidates:
                    d=int(date)
                    h=int(entries[k][d,j])
                    day=bool(sig['Xsignal'][d,j])
                    if prior is not None and d<=prior['release']:
                        if day:
                            code=5
                            if prior['q']:
                                stamp=int(prior['sell'])+54*(int(prior['day'])-d)
                                code=3 if stamp>=h else 4
                            reasons[d,j]=2 if policy.edge(k)+d>=len(n) else code
                        continue
                    flag,why,src=policy.select(p,k,d,j,prior,day,h,late,morning)
                    reasons[d,j]=why
                    if not flag:
                        continue
                    origin[d,j]=flag
                    slot=slots[d,j]=[0,h,51,2][flag]
                    accepted[d,j]=np.isfinite(p.close[f+d,j,slot-1])
                    a=orders[idx]
                    idx+=1
                    assert (a['day'],a['source_day'],a['origin'],a['known_at'])==(d,src,flag,d*54+slot)
                    assert (a['prev_release'],a['previous_at'])==((-1,-1) if prior is None else
                                                               (prior['release'],prior['sold_at']))
                    stamp=54*d+int(a['sell']) if a['q'] else -1
                    assert a['sold_at']==stamp and (prior is None or prior['sold_at']<d*54)
                    due,end,t=policy.stop(k,d,j,flag,n,bool(a['q']))
                    assert (a['release'],a['nday'])==(end,t) and stamp//54<=end<len(n)
                    p.decisions[k,f+d,j]=due
                    prior=a
                assert len(orders)==idx
            for key,val in zip(('origin','reason','entry','accepted','accept'),
                               (origin,reasons,slots,origin!=0,accepted)):
                assert np.array_equal(masks[k+'_'+key],val)
    p.calendar_proof=calendar
    p.expected=lambda k,i,j,*args:p.decisions[k,i,j]
    def reschedule(k,b,cfg,funds,sig):
        m=p.masks
        return dict(sig,**{k+'entry':m[k+'_entry'],k+'signal':m[k+'_accepted'],
                          k+'accept':m[k+'_accept']}),m[k+'_entry']
    p.reschedule=reschedule
    def prove(b,v,cfg):
        for k,x in b.items():
            assert v[k]['omitted']==lost(p,p.masks[k+'_reason'],b['X'])
            assert v[k]['pieces']==[
                part[1:4] for part in lost(p,p.masks[k+'_origin'],x)]
        for k,h,_ in pairs:
            flow_check(p,b[k],b[h],v[k],cfg)
            early=earliest_net(b[k],p.split)-earliest_net(b['X'],p.split)
            assert v[k]['frequent']==[early/100,(sum(b[k]['net'])-sum(b['X']['net'])-early)/100]
    p.prove_pairs=prove
    return entries


def verify365(p,sig):
    class Response:
        @staticmethod
        def edge(k):
            return 4 if k=='X' else 8

        @staticmethod
        def select(p,k,d,j,a,x,h,late,morning):
            special=(a is not None and a['nday']!=-1 and d-int(a['day']) in (5,6,7,8)
                     and k in 'ABC')
            day=x and d+Response.edge(k)<len(late)
            code=int(x)*2
            if special and k=='B' and morning[d,j] and d<len(late)-4:
                return 3,6*int(x),int(a['day'])
            if day:
                if special and k=='C':
                    if a['x']>p.close[d+p.first,j,h-1]:
                        return 1,1,int(a['day'])
                    return 0,7,-1
                return 1,1,-1
            if special and k=='A' and late[d,j]:
                return 2,code,int(a['day'])
            return 0,code,-1

        @staticmethod
        def stop(k,d,j,flag,n,paid):
            if k=='X' or flag>1:
                return 224,d+4,-1
            dates=np.flatnonzero(n[d:d+4,j]) if paid else []
            horizon=4 if len(dates) else 8
            return horizon*54+8,d+horizon,d+int(dates[0]) if len(dates) else -1
    entries=verify(p,sig,'ABCTX',[(k,'T',0.) for k in 'ABC'],Response)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        assert v['C']['prevented']==lost(p,p.masks['C_reason'],b['T'])
    p.prove_pairs=prove
    return entries
