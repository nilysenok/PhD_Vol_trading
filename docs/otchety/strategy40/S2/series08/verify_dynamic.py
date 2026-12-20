"""Reconstruct the first eligible appointment on each name and every skipped signal."""
import numpy as np
from series07.verify_wait import base,protect
from series07.verify_final import flow_check
from series03.verify_orders import up
from series04.verify import reserve
from .verify_horizon import earliest_net


def reasons(p,m,x):
    codes=m[x['day'],x['j']]
    return [[[int(z.sum()),int(x['net'][z].sum())/100] for z in
             ((codes==i)&part&(x['q']>0) for i in range(6))]
            for part in (x['day']<p.split,x['day']>=p.split)]


def reconstruct(p,sig,hold,end,pairs,keys):
    raw=base(p)
    ref=dict(sig)
    for k in keys:
        assert np.all(sig[k+'anchor']==(224 if k=='X' else 440))
        ref[k+'anchor']=sig['Xanchor']
    entries=protect(p,ref,raw,keys,lambda k,i,j,h:(h,True),{})
    del p.proof
    n=reserve(p,up(p)[2],5)
    def event(i,j):
        return next((t for t in range(i,i+4) if n[t,j]),-1)
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert entries[k][i-p.first,j]+cfg.delay<=44
        return hold(k,i,j,event(i,j),raw[2][0][i,j])
    p.expected=expected
    def calendar(b,cfg,masks):
        p.reconstructed={}
        for k,r in b.items():
            short=k=='X'
            width=4 if short else 8
            shape=sig[k+'signal'].shape
            get=lambda name:masks[k+'_'+name]
            assert all(get(f).shape==shape for f in ('accepted','reason','last','previous','known_at'))
            assert np.array_equal(get('reason')!=0,sig[k+'signal'])
            for f in ('last','previous','known_at'):
                assert np.all(get(f)[~sig[k+'signal']]==-1)
            idx={(int(a['day']),int(a['j'])):a for a in r}
            assert len(idx)==len(r)
            selected=p.reconstructed[k]=np.zeros(shape,bool)
            for j in range(shape[1]):
                prev=actual=release=-1
                for d0 in np.flatnonzero(sig[k+'signal'][:,j]):
                    d=int(d0)
                    known=54*d+int(entries[k][d,j])
                    pending=actual>=known
                    last=prev+width if pending else release
                    assert (get('previous')[d,j],get('last')[d,j],get('known_at')[d,j])==(prev,last,known)
                    if d+width>=len(p.days):
                        code=2
                    elif d>last:
                        code=1
                    elif actual<0:
                        code=5
                    elif pending:
                        code=3
                    else:
                        code=4
                    assert code==get('reason')[d,j]
                    assert ((d,j) in idx)==(code==1)
                    if code!=1:
                        continue
                    a=idx[d,j]
                    selected[d,j]=True
                    assert (a['previous_at'],a['prev_release'],a['known_at'])==(actual,release,known)
                    assert actual<0 or actual//54<d
                    prev=d
                    when=event(p.first+d,j) if a['q'] and not short else -1
                    assert a['nday']==(-1 if when<0 else when-p.first)
                    actual=d*54+int(a['sell']) if a['q'] else -1
                    release=end(k,d,a)
                    assert a['sold_at']==actual and a['release']==release
                    if a['q']:
                        assert actual//54<=release
                    if a['status'] in ('no_budget','filter'):
                        assert not a['posted'] and not a['guard']
            assert np.array_equal(selected,get('accepted'))
            assert np.array_equal(np.argwhere(selected),np.column_stack((r['day'],r['j'])))
        p.masks=masks
    p.calendar_proof=calendar
    def reschedule(k,b,cfg,funds,sig):
        return dict(sig,**{k+'signal':p.reconstructed[k]}),entries[k]
    p.reschedule=reschedule
    def prove(b,v,cfg):
        mask=lambda k:p.masks[k+'_reason']
        for k in b:
            assert v[k]['unavailable']==reasons(p,mask(k),b['X'])
            assert v[k]['blocked']==[int((mask(k)==i).sum()) for i in range(6)]
        for k,d,_ in pairs:
            x,y=b[k],b[d]
            flow_check(p,x,y,v[k],cfg)
            assert v[k]['extra']==reasons(p,mask(d),x)
            assert v[k]['lost']==reasons(p,mask(k),y)
            early=earliest_net(x,p.split)-earliest_net(b['X'],p.split)
            assert v[k]['frequent']==[early/100,(sum(x['net'])-sum(b['X']['net'])-early)/100]
    p.prove_pairs=prove
    return entries


def verify358(p,sig):
    def hold(k,i,j,t,ref):
        if k=='X':
            return 224
        if t>=0:
            confirmed=p.close[t+1,j,0]>p.close[t+1,j,1]
            return 278+(t-i)*54 if k in 'CV' and confirmed else 224
        if k in 'BU':
            f=p.close[i+4,j,1]
            return 440 if np.isfinite(f) and ref>f else 224
        return 440
    def end(k,d,a):
        if k=='X':
            return d+4
        if k in 'TUV' or not a['q']:
            return d+8
        return d+int(a['sell'])//54
    return reconstruct(p,sig,hold,end,[('A','T',0),('B','U',0),('C','V',0)],'ABCTUVX')


def verify359(p,sig):
    def hold(k,i,j,t,ref):
        return 440 if t<0 and k!='X' else 224
    def end(k,d,a):
        if k=='X':
            return d+4
        if k!='U' and a['q']:
            return d+int(a['sell'])//54
        expiry={'A':{'no_budget':4,'sub_lot':4},'B':{'guard':0}}
        return d+(0 if k=='C' else expiry.get(k,{}).get(str(a['status']),8))
    entries=reconstruct(p,sig,hold,end,[(k,'T',0.) for k in 'ABC'],'ABCTUX')
    prior=p.prove_pairs
    def verify(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABCT':
            flow_check(p,b[k],b['U'],v[k]['fixed'],cfg)
    p.prove_pairs=verify
    return entries


def verify371(p,sig):
    def end(k,d,a):
        if not a['effective']:
            return d
        if k=='U' or not a['q'] and k!='X':
            return d+8
        return d+(4 if k=='X' else int(a['sell'])//54)
    entries=reconstruct(p,sig,lambda k,i,j,t,r:224 if t>=0 or k=='X' else 440,
                        end,[(k,'T',0.) for k in 'ABC'],'ABCTUX')
    def snap(b,cfg):
        p.weights={}
        for k,r in b.items():
            state={}
            for a in r:
                d,j=int(a['day']),int(a['j'])
                prev,streak,just=state.get(j,(-1,0,False))
                assert (a['last_buy'],a['streak'])==(prev,streak)
                deeper=prev<0 or sig[k+'shock'][d,j]<sig[k+'shock'][prev,j]
                reject=k=='A' and just or k=='B' and just and streak==2 or k=='C' and not deeper
                p.weights[k,d,j]=int(not reject)
                if reject:
                    assert a['status']=='filter' and a['release']==d and a['posted']==0
                state[j]=(d,0 if a['due']==224 else min(2,streak+1),True) if a['q'] else (prev,streak,False)
    p.snapshot=snap
    p.check_weight=lambda k,d,j,prior:p.weights[k,d,j]
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            flow_check(p,b[k],b['U'],v[k]['fixed'],cfg)
            x=b[k]
            m=x['effective']==0
            counted=[]
            for early in (True,False):
                keys={(a['j'],a['day']) for a in x[m] if bool(a['day']<p.split)==early}
                totals=[a['net'] for a in b['T'] if a['q'] and (a['j'],a['day']) in keys]
                counted.append([len(keys),len(totals),sum(totals)/100])
            assert v[k]['declined']==counted
    p.prove_pairs=prove
    return entries
