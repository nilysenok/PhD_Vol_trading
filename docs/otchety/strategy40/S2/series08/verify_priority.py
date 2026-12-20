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


def combined(p,sig,keys,pairs,policy,second):
    entries=verify(p,sig,keys,pairs,policy)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        days=np.zeros_like(p.present[p.first:],int)
        dates=days.transpose(1,0,2).copy().reshape(17,-1)
        for a in b['X'][b['X']['q']>0]:
            start=int(a['day'])*54
            dates[a['j'],start+int(a['buy']):start+int(a['sell'])]=start+int(a['buy'])+1
        for k,r in b.items():
            amounts=np.zeros((2,3,3),np.int64)
            for x in r[(r['q']>0)&(r['origin']==2)]:
                d,j=int(x['day']),x['j']
                t=d*54+int(x['buy'])
                z=d*54+int(x['sell'])
                common=dates[j,t:z]
                labels=common[common>0]
                status=0 if not labels.size else 1 if labels.min()<=t else 2
                present=p.present[p.first+d:p.first+z//54+1,j].ravel()[int(x['buy']):int(x['sell'])]
                amounts[int(d>=p.split),status]+=[1,x['net'],np.sum((common>0)&present)]
            assert np.array_equal(v[k]['overlap'],amounts/[1,100,1])
            if k in 'ABC':
                flow_check(p,r,b[second],v[k]['other'],cfg)
                early=earliest_net(r,p.split)-earliest_net(b[second],p.split)
                assert [early/100,(sum(r['net'])-sum(b[second]['net'])-early)/100]==v[k]['alternative']
    p.prove_pairs=prove
    return entries


def verify366(p,sig):
    class Response:
        @staticmethod
        def edge(k):
            return 4+4*int(k=='T')

        @staticmethod
        def select(p,k,d,j,a,x,h,late,morning):
            if k=='T' and d>=len(late)-8:
                return 0,2*int(x),-1
            if k=='R':
                return 2*int(late[d,j]),6*int(x),-1
            if x:
                return 1,1,-1
            if k=='X' or not late[d,j]:
                return 0,0,-1
            if k!='B':
                return 2,0,-1
            if a is not None and a['sold_at']>=0 and a['buy']<45:
                return 2,0,int(a['day'])
            return 0,0,-1

        @staticmethod
        def stop(k,d,j,flag,n,paid):
            if k=='C' and flag==2:
                return 62,d+1,-1
            return 224,d+Response.edge(k),-1
    entries=combined(p,sig,'ABCTXR',[(k,'X',0.) for k in 'ABC'],Response,'T')
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        x,y=(b[k][b[k]['buy']>=51] for k in 'CA')
        flow_check(p,x,y,v['C']['evening'],cfg)
    p.prove_pairs=prove
    return entries


def verify367(p,sig):
    class Response:
        @staticmethod
        def edge(k):
            return 8 if k in 'ABCUR' else 4

        @staticmethod
        def select(p,k,d,j,a,x,h,late,morning):
            dmax=len(late)-d-1
            code=0
            if x:
                code=2 if dmax<Response.edge(k) else 6
                if k!='R' and code!=2:
                    return 1,1,-1
            if k in 'ABCTR' and late[d,j] and (k not in 'CR' or dmax>=8):
                return 2,code,-1
            return 0,code,-1

        @staticmethod
        def stop(k,d,j,flag,n,paid):
            mark=-1
            if flag==2:
                hold=8 if k in 'RC' else 4
                if paid and k=='C':
                    days=np.flatnonzero(sig['Xsignal'][d+1:d+4,j])
                    if days.size:
                        mark=d+1+int(days[0])
                        hold=mark+4-d
            elif k in 'TX':
                hold=4
            else:
                hold=8
                dates=np.flatnonzero(n[d:d+(8 if k=='B' else 4),j])
                if paid and dates.size:
                    mark=d+int(dates[0])
                    hold=mark-d+1 if k=='B' else 4
            return 54*hold+8,d+hold,mark
    entries=combined(p,sig,'ABCTUXR',[(k,'T',0.) for k in 'ABC'],Response,'U')
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABC':
            r=b[k]
            flow_check(p,r[r['buy']>=51],b['R'],v[k]['late'],cfg)
            flow_check(p,r[r['buy']<51],b['U'],v[k]['day'],cfg)
            altered=np.zeros((2,2),int)
            for x in r[r['q']>0]:
                d=int(x['day'])
                y=b['T']
                m=(y['day']==d)&(y['j']==x['j'])&(y['buy']==x['buy'])&(y['q']>0)
                altered[int(d>=p.split)]+=[int(m.any() and x['due']!=224),int(x['buy']>=51 and x['due']<440 and k=='C')]
            assert np.array_equal(v[k]['altered'],altered)
        z=np.zeros((2,3,3),np.int64)
        y=b['U']
        for x in b['R'][b['R']['q']>0]:
            d,j=int(x['day']),x['j']
            seen=0
            count=0
            for a in y[(y['q']>0)&(y['j']==j)&(abs(y['day']-d)<=8)]:
                t=54*(int(a['day'])-d)
                left=max(int(x['buy']),t+int(a['buy']))
                right=min(int(x['sell']),t+int(a['sell']))
                if left<right:
                    if not seen:
                        seen=1 if t+int(a['buy'])<x['buy'] else 2
                    count+=p.present[p.first+d:p.first+d+9,j].ravel()[left:right].sum()
            z[int(d>=p.split),seen]+=[1,int(x['net']),count]
        assert np.array_equal(v['R']['joint_hours'],z/[1,100,1])
    p.prove_pairs=prove
    return entries
