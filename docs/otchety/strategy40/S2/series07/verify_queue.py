

"""Independent event-time construction and signed attribution for joint schedules."""
import numpy as np
from series03.verify_orders import recovery
from series04.verify import reserve
from .verify_final import flow_check,protected_fill
from .verify_late import pressure
from check_signals import robust


def late(p,slot=51):
    y=p.close[:,:,slot-1]
    z=np.log(y/np.roll(y,1,axis=0))
    z[0]=np.nan
    return y,z,robust(z)


def check(p,sig,sources,codes,due,last):
    entries={}
    for k,index in codes.items():
        yes=index>0
        slot=np.full(index.shape,2)
        vals=np.full((3,*index.shape),np.nan)
        for n,(clock,inputs) in sources.items():
            where=index==n
            slot[where]=np.broadcast_to(clock,index.shape)[where]
            for z,t in zip(vals,inputs):
                z[where]=t[where]
        for name,val in zip(('reference','shock','scale'),vals):
            assert np.allclose(sig[k+name],val[p.first:],atol=1.e-12,rtol=0,equal_nan=True)
        allowed=np.zeros_like(yes)
        for i,j in zip(*np.where(yes)):
            assert 0<slot[i,j]<=51
            allowed[i,j]=np.isfinite(p.close[i,j,slot[i,j]-1])
        for name,val in [('entry',slot),('signal',yes),('accept',allowed),('origin',index),
                         ('anchor',due[k]),('release',np.where(yes,last[k],-1))]:
            assert np.array_equal(sig[k+name],val[p.first:])
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        entries[k]=slot[p.first:]
    p.submitted=lambda *args:protected_fill(*args,p)
    return entries


def verify335(p,sig):
    z,s,u,_=recovery(p)
    h=reserve(p,u,1)
    e=reserve(p,pressure(p,49,51),4)
    values=late(p)
    src={1:(46,(p.close[:,:,45],z,s)),2:(51,values),3:(51,values)}
    codes={k:np.zeros(h.shape,int) for k in 'ABCTU'}
    due={k:np.full(h.shape,224) for k in codes}
    last={k:np.full(h.shape,-1) for k in codes}
    codes['T'][h]=1
    due['T'][h]=62
    for i,j in zip(*np.where(h)):
        last['T'][i,j]=i-p.first+1
    for i,j in zip(*np.where(e)):
        for k in 'CU':
            codes[k][i,j]=2
            last[k][i,j]=i-p.first+4
        if h[i,j]:
            due['C'][i,j]=62
    for k in 'AB':
        for i in range(p.first,len(h)):
            for j in np.flatnonzero(e[i]|h[i]):
                d=i-p.first
                if max(last[k][i-4:i,j])>=d:
                    continue
                chosen=bool(h[i,j])
                codes[k][i,j]=1 if chosen else 2
                due[k][i,j]=62 if chosen else 224
                postpone=k=='B' and chosen and e[i,j]
                last[k][i,j]=d+(1 if chosen and not postpone else 4)
                if postpone:
                    codes[k][i+2,j],last[k][i+2,j],due[k][i+2,j]=3,d+4,116
    entries=check(p,sig,src,codes,due,last)
    def snapshot(b,cfg):
        p.sold={(x['day'],x['j']) for x in b['B'] if x['origin']==1 and x['q'] and 54<=x['sell']<108}
    def weight(k,d,j,prior):
        return int(codes[k][p.first+d,j]!=3 or (d-2,j) in p.sold)
    p.snapshot,p.check_weight=snapshot,weight
    def prove(b,v,cfg):
        for k,x in b.items():
            groups=np.zeros((3,2),np.int64)
            actions=[0,0]
            prev={}
            for r in x:
                d,j=int(r['day']),r['j']
                i=p.first+d
                a=codes[k][i,j]
                assert (r['origin'],r['release'],r['episode'])==(a,last[k][i,j],d-2 if a==3 else d)
                if a==3:
                    assert prev[j]==d+2 and r['release']==d+2
                else:
                    assert prev.get(j,-1)<d
                    prev[j]=r['release']
                assert not r['q'] or d+int(r['sell'])//54<=r['release']
                if r['q']:
                    groups[a-1]+=[1,r['net']]
                    take=k=='A' and a==1 or k=='B' and a==3 or k=='C' and r['sell']<108
                    actions[int(d>=p.split)]+=int(take)
            t=v[k]
            assert np.array_equal(t['counts'],groups[:,0]) and np.array_equal(t['pieces'],groups[:,1]/100)
            if k in 'ABC':
                assert actions==t['actions']
                for r in ('TUA' if k=='B' else 'TU'):
                    flow_check(p,x,b[r],t[r],cfg)
    p.prove_pairs=prove
    return entries


def joint_sources(p):
    from series06.verify_pause import original_group
    from series05.verify_loss import hits
    from .verify_wait import base
    z,s,u=hits(p)
    m=original_group(p,u)
    morning=tuple(np.roll(a,1,axis=0) for a in (p.close[:,:,45],z,s))
    a,h,values=base(p)
    r,v,b,_=recovery(p)
    options={1:m,2:a,3:reserve(p,b,1),4:reserve(p,pressure(p,49,51),4)}
    src={1:(2,morning),2:(h,values),3:(46,(p.close[:,:,45],r,v)),4:(51,late(p))}
    return options,src


def chronological(p,options,order):
    index=np.zeros(options[1].shape,int)
    for j in range(index.shape[1]):
        possible=sorted((i,k) for k in order for i in np.flatnonzero(options[k][:,j]))
        next_free=p.first
        for i,k in possible:
            end=i+(1 if k==3 else 4)
            if i>=next_free and end<len(index):
                index[i,j]=k
                next_free=end+1
    return index


def verify336(p,sig):
    from series04.verify_path import sectors
    from .verify_retry import historical
    from book import Scenario
    groups={j:set(g) for g in sectors() for j in g}
    other=set(range(17))-groups.keys()
    options,src=joint_sources(p)
    idx=chronological(p,options,(1,2,3,4))
    due=np.full(idx.shape,224)
    due[idx==3]=62
    end=np.arange(len(idx))[:,None]-p.first+due//54
    mapping=lambda x:dict.fromkeys('ABCT',x)
    entries=check(p,sig,src,mapping(idx),mapping(due),mapping(end))
    counts={}
    def weight(k,d,j,prior):
        i=p.first+d
        t=entries[k][d,j]
        same=[a for a in np.flatnonzero(idx[i]) if entries[k][d,a]==t]
        counts[d,j]=len(same)
        if k=='A':
            available=groups.get(j,other).intersection(same)
            best=min(available,key=lambda a:(-historical(p,i,a,t,Scenario()),a))
            return float(j==best)
        if k=='B':
            return divmod(10**6,len(same))[0]/10**6
        return float(.5 if k=='C' and idx[i,j] in (1,2) else 1.)
    p.check_weight=weight
    def prove(b,v,cfg):
        for k,r in b.items():
            amounts=np.zeros((4,2),np.int64)
            changed=[0,0]
            for x,y in zip(r,b['T']):
                d,j=int(x['day']),x['j']
                assert (x['cohort'],x['origin'],x['episode'],x['release'])==(
                      counts[d,j],idx[d+p.first,j],d,end[d+p.first,j])
                assert (x['day'],x['j'],x['buy'])==(y['day'],y['j'],y['buy'])
                if x['q']:
                    amounts[x['origin']-1]+=[1,x['net']]
                changed[int(d>=p.split)]+=int(x['q']!=y['q'])
            t=v[k]
            assert np.array_equal(t['counts'],amounts[:,0]) and np.array_equal(t['pieces'],amounts[:,1]/100)
            assert t['simultaneous']==sum(r['cohort']>1) and t['partial']==sum(r['effective']<1)
            if k!='T':
                assert changed==t['changed']
                flow_check(p,r,b['T'],t,cfg)
    p.prove_pairs=prove
    return entries


def verify337(p,sig):
    from .verify_prior import cash330
    from series05.verify_loss import hits
    options,src=joint_sources(p)
    strong=options[1]
    options[1]=hits(p)[2]
    src[2]=src[2][0]+3,src[2][1]
    shape=strong.shape
    times=np.full(shape,2)
    codes={k:np.zeros(shape,int) for k in 'ABCTUVW'}
    last={k:np.full(shape,-1) for k in codes}
    due={k:np.full(shape,224) for k in codes}
    for i in range(p.first,len(strong)-4):
        for j in range(shape[1]):
            period,key=divmod(i-p.first+7*j,22)
            if not key:
                times[i,j]=[2,34,51][period%3]
                codes['W'][i,j]=5
                last['W'][i,j]=i-p.first+4
    src[5]=times,(np.full(shape,np.nan),)*3
    for k,r,order in [('A','T',(1,4)),('B','U',(1,2,4)),('C','V',(1,2,3,4))]:
        idx=chronological(p,options,order)
        codes[k]=codes[r]=idx
        for i,j in zip(*np.where(idx)):
            tag=idx[i,j]
            last[r][i,j]=last[k][i,j]=i-p.first+(1 if tag==3 else 4)
            due[r][i,j]=62
            if tag==3 or tag==1 and not strong[i,j]:
                due[k][i,j]=62
    entries=check(p,sig,src,codes,due,last)
    p.check_weight=lambda *args:1
    def prove(b,v,cfg):
        for k,r in b.items():
            amounts=np.zeros((5,2),np.int64)
            blocked={}
            for x in r:
                d,j=int(x['day']),x['j']
                i=d+p.first
                assert (x['origin'],x['release'],x['episode'])==(codes[k][i,j],last[k][i,j],d)
                assert blocked.get(j,-1)<d
                blocked[j]=int(x['release'])
                if x['q']:
                    assert d+int(x['sell'])//54<=blocked[j]
                    amounts[x['origin']-1]+=[1,x['net']]
            t=v[k]
            assert np.array_equal(t['counts'],amounts[:,0]) and np.array_equal(t['pieces'],amounts[:,1]/100)
        for k,r,origin in zip('ABC','TUV',(4,2,3)):
            x,y=b[k],b[r]
            counts=np.zeros((2,2),int)
            for a,c in zip(x,y):
                assert tuple(a[z] for z in ('day','j','buy','q','debit'))==tuple(c[z] for z in ('day','j','buy','q','debit'))
                if a['q']:
                    counts[int(a['day']>=p.split)]+=[a['sell']!=c['sell'],a['origin']==origin]
            t=v[k]
            assert np.array_equal(t['changed'],counts[:,0]) and np.array_equal(t['added'],counts[:,1])
            cash330(p,x,y,t)
            flow_check(p,x,b['W'],t['regular'],cfg)
            if k!='A':
                z=b['A' if k=='B' else 'B']
                flow_check(p,x,z,t['previous'],cfg)
                def early(r):
                    result=0
                    for a in r[r['day']<p.split]:
                        result+=int(a['net'])-sum(a['future_net'][p.split-int(a['day'])-1:])
                    return result
                first=early(x)-early(z)
                assert t['delta']==[first/100,(x['net'].sum()-z['net'].sum()-first)/100]
    p.prove_pairs=prove
    return entries
