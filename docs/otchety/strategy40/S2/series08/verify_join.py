"""Reconstruct prior holdings directly from each stock's ledger and priced sales."""
import numpy as np
from series07.verify_wait import base,protect
from series07.verify_final import protected_fill,flow_check
from series07.verify_late import pressure
from series05.verify_loss import previous
from series03.verify_orders import up
from series04.verify import reserve
from series04.verify_path import sectors
from .verify_horizon import earliest_net


def verify(p,sig,keys,policy,targets):
    raw=base(p)
    ref=dict(sig)
    for k in keys:
        assert np.all(sig[k+'anchor']==(224 if k=='X' else 440))
        ref[k+'anchor']=sig['Aanchor']*0+224
    entries=protect(p,ref,raw,keys,lambda k,i,j,h:(h,True),{})
    p.submitted=lambda *args:protected_fill(*args,p)
    f=p.first
    n=reserve(p,up(p)[2],5)[f:]
    late=reserve(p,pressure(p,49,51)&previous(p),4)[f:]
    morning=p.close[f:,:,1]<np.minimum(p.close[f:,:,0],p.close[f-1:-1,:,45])
    with np.load(p.archive/'sources.npz') as data:
        for key,x in [('n',n),('morning',morning),('late',late)]:
            assert np.array_equal(data[key],x)
    m=np.zeros_like(n)
    m[1:]=n[:-1]&(p.close[f+1:,:,0]>p.close[f+1:,:,1])
    first=reserve(p,raw[0],8)[f:]
    lag=np.zeros_like(m)
    lag[4:]=first[:-4]&(p.close[f+4:,:,1]<raw[2][0][f:-4])
    with np.load(p.archive/'rights.npz') as data:
        for key,x in [('M',m),('D',first),('L',lag)]:
            assert np.array_equal(data[key],x)
    day=raw[0][f:]
    def calendar(b,cfg,masks):
        p.decisions={}
        p.masks=masks
        p.cut_peer=np.zeros((2,2,2),np.int64)
        for k,r in b.items():
            shape=n.shape
            origin=np.zeros(shape,int)
            reasons=np.zeros(shape,int)
            slots=np.full(shape,2)
            accepted=np.zeros(shape,bool)
            held=np.zeros_like(m)
            for x in r[r['q']>0]:
                d=int(x['day'])
                held[d+1:d+int(x['sell'])//54+1,x['j']]=True
            peers=np.zeros_like(held)
            for g in sectors():
                for j in g:
                    peers[:,j]=held[:,[l for l in g if l!=j]].any(1)
            assert np.array_equal(peers,masks[k+'_neighbors'])
            twin=dict(H='A',I='B',J='C').get(k)
            for j in range(shape[1]):
                prior=None
                idx=0
                orders=r[r['j']==j]
                if twin:
                    main=b[twin][b[twin]['j']==j]
                    candidates=main['day']
                else:
                    candidates=policy.events(k,j,day,late,m,lag)
                for date in candidates:
                    d=int(date)
                    if twin:
                        x=main[idx]
                        flag,slot,src,end=x['origin'],int(x['buy'])-cfg.delay,x['source_day'],x['release']
                    else:
                        flag,slot,src,end=policy.choose(k,d,j,day,entries[k],late,m,first,lag)
                        if not flag:
                            reasons[d,j]=2
                            continue
                        if prior is not None and d<=prior['release']:
                            code=5
                            if prior['q']:
                                stamp=int(prior['sell'])+54*(int(prior['day'])-d)
                                code=3 if stamp>=slot else 4
                            reasons[d,j]=code
                            continue
                    reasons[d,j]=1
                    origin[d,j]=flag
                    slots[d,j]=slot
                    accepted[d,j]=np.isfinite(p.close[f+d,j,slot-1])
                    a=orders[idx]
                    idx+=1
                    assert (a['day'],a['source_day'],a['origin'],a['known_at'])==(d,src,flag,d*54+slot)
                    assert (a['prev_release'],a['previous_at'])==((-1,-1) if prior is None else
                                                               (prior['release'],prior['sold_at']))
                    stamp=54*d+int(a['sell']) if a['q'] else -1
                    assert a['sold_at']==stamp and (prior is None or prior['sold_at']<d*54 and prior['release']<d)
                    due,mark=0,-1
                    if a['q']:
                        if twin:
                            due=policy.short(flag)
                        else:
                            due,mark=policy.exit(p,k,d,j,n,m,day,late,peers,flag,end,a)
                            end=d+due
                    assert (a['release'],a['nday'])==(end,mark) and stamp//54<=end<len(n)
                    p.decisions[k,f+d,j]=due*54+8
                    prior=a
                assert len(orders)==idx
            for key,val in zip(('origin','reason','entry','accepted','accept'),
                               (origin,reasons,slots,origin!=0,accepted)):
                assert np.array_equal(masks[k+'_'+key],val)
    p.calendar_proof=calendar
    p.expected=lambda k,i,j,*args:p.decisions[k,i,j]
    def reschedule(k,b,cfg,funds,sig):
        a=p.masks
        return dict(sig,**{k+'entry':a[k+'_entry'],k+'signal':a[k+'_accepted'],
                          k+'accept':a[k+'_accept']}),a[k+'_entry']
    p.reschedule=reschedule
    def prove(b,v,cfg):
        for k,r in b.items():
            z=np.zeros((2,4,3),np.int64)
            for side,yes in enumerate((r['day']<p.split,r['day']>=p.split)):
                for l in range(4):
                    a=r[yes&(r['origin']==l+1)&(r['q']>0)]
                    z[side,l]=[len(a),a['net'].sum(),np.sum(a['sell']//54)]
            assert np.array_equal(v[k]['pieces'],z/[1,100,1])
            if k not in 'ABC':
                continue
            y=b[dict(A='H',B='I',C='J')[k]]
            good=(y['q']>0)&(r['q']>0)&(r['sell']>y['sell'])
            actions=np.zeros((2,4),int)
            for a in r[good]:
                actions[int(a['day']>=p.split),a['origin']-1]+=1
            assert np.array_equal(actions,v[k]['actions'])
            for h in targets[k]:
                t=v[k][h]
                flow_check(p,r,b[h],t,cfg)
                first=earliest_net(r,p.split)-earliest_net(b[h],p.split)
                assert [first/100,(sum(r['net'])-sum(b[h]['net'])-first)/100]==t['money']
    p.prove_pairs=prove
    return entries


def verify376(p,sig):
    class Response:
        @staticmethod
        def events(k,j,day,late,m,lag):
            return np.flatnonzero(day[:,j]|late[:,j])

        @staticmethod
        def choose(k,d,j,day,h,late,m,first,lag):
            if k!='R' and day[d,j]:
                return 1,int(h[d,j]),-1,d+4+4*int(k in 'ACU' and first[d,j])
            if k!='X' and late[d,j]:
                end=d+4+4*int(k in 'BCU')
                if end<len(day):
                    return 2,51,-1,end
            return 0,0,-1,0

        @staticmethod
        def short(flag):
            return 4

        @staticmethod
        def exit(p,k,d,j,n,m,day,late,peers,flag,end,a):
            if end-d==4:
                return 4,-1
            offset=int(flag==2)
            candidates=np.flatnonzero((m if offset else n)[d+offset:d+4+offset,j])
            if k=='C' and peers[d,j]:
                if not candidates.size:
                    p.cut_peer[int(d>=p.split),offset]+=[1,a['net']]
                return 4,-1
            return (4,d+offset+int(candidates[0])) if candidates.size else (8,-1)
    entries=verify(p,sig,'ABCTUXRHIJ',Response,dict(A='THXR',B='TIXR',C='TJXRU'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        assert np.array_equal(v['C']['removed'],p.cut_peer/[1,100])
    p.prove_pairs=prove
    return entries


def verify377(p,sig):
    from series05.verify_loss import hits
    from series06.verify_pause import original_group
    strong=original_group(p,hits(p)[2])[p.first:]
    class Response:
        @staticmethod
        def events(k,j,day,late,m,lag):
            if k=='W':
                return range((-7*j)%24,len(day)-8,24)
            if k=='X':
                return np.flatnonzero(day[:,j])
            if k=='U':
                return np.flatnonzero(m[:,j])
            return np.union1d(np.where(m[:,j])[0],np.where((lag if k=='B' else day)[:,j]|late[:,j])[0])

        @staticmethod
        def choose(k,d,j,day,h,late,m,first,lag):
            if k=='W':
                t=(d+7*j)%96
                flag,slot,span={0:(3,2,1),24:(4,8,4),48:(1,25,8),72:(2,51,4)}[t]
                return flag,slot,-1,d+span
            schedule=[]
            if k!='X' and m[d,j]:
                schedule.append((2,3,d-1,d+4))
            if k=='B' and lag[d,j]:
                schedule.append((8,4,d-4,d+4))
            if k in 'XAC' and day[d,j]:
                schedule.append((int(h[d,j]),1,-1,d+(4 if k=='X' or d>=len(day)-8 else 8)))
            if k in 'ABC' and late[d,j]:
                schedule.append((51,2,-1,d+4))
            slot,flag,src,end=min(schedule)
            return flag,slot,src,end

        @staticmethod
        def short(flag):
            return 4-3*int(flag==3)

        @staticmethod
        def exit(p,k,d,j,n,m,day,late,peers,flag,end,a):
            if k=='W':
                return end-d,-1
            if flag==3 and not strong[d,j]:
                return 1,-1
            if end==d+4:
                return 4,-1
            nday=np.flatnonzero(n[d:d+4,j])
            if nday.size:
                return 4,d+int(nday[0])
            if k=='C':
                early=m[d+1:d+5,j]|p.lag[d+1:d+5,j]
                orders=[(d+int(h)+1,2,1) for h in np.flatnonzero(early)]
                orders.extend((d+int(h),51,0) for h in np.flatnonzero(late[d:d+4,j]))
                if orders:
                    t,slot,label=min(orders)
                    p.cut_peer[int(d>=p.split),label]+=[1,a['net']]
                    return 4,t
            return 8,-1
    with np.load(p.archive/'rights.npz') as data:
        p.lag=data['L']
    entries=verify(p,sig,'ABCXUWHIJ',Response,dict(A='HXUW',B='IXUW',C='JXUWA'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        assert np.array_equal(v['C']['competition'],p.cut_peer/[1,100])
    p.prove_pairs=prove
    return entries
