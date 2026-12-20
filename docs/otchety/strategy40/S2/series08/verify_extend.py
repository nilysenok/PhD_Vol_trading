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
