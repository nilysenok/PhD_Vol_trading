"""Intraday decisions observed strictly before trade."""
import numpy as np
from audit import integer,amount
from .verify_day import clock_rows,filtered,ordinary,install_proof


def verify273(p,sig):
    def generate():
        for h,z,sc,masks in clock_rows(p):
            x=p.close[:,:,h+3:h+6]
            d=masks[0]&np.isfinite(x).all(2)&(x[:,:,2]<p.open[:,:,h+3])
            a,b,c=[np.zeros_like(d) for t in range(3)]
            for i,j in zip(*np.where(d)):
                index=np.s_[i,j,h:h+6]
                y=p.close[index]
                o=p.open[index]
                low=p.low[index]
                w=low*p.volume[index]
                a[i,j]=np.log(y[5]/o[3])>z[i,j] and sum(w[3:])>sum(w[:3])
                u,r=np.log(y[4:]/o[4:])/w[4:]
                b[i,j]=u<r<0
                t=low.argmin()
                c[i,j]=(t<5 and t==w.argmax() and sum(w==w[t])==1 and sum(low==low[t])==1
                        and all(y[k]>y[k-1] for k in range(t+1,6)))
            yield h,z,sc['A'],(a,b,c,d)
    entry=filtered(p,sig,generate())
    previous=p.proof
    def proof(key,book,report):
        previous(key,book,report)
        sums=[0,0]
        counts=[0,0]
        for r in book[book['q']>0]:
            o=p.open[p.first+r['day'],r['j'],r['buy']-3]
            if np.isfinite(o):
                part=int(r['day']>=p.split)
                a,b=(amount(x,int(r['q']),p.scenario.bp) for x in (o,r['o']))
                sums[part]+=integer(a)+integer(a/2000)-integer(b)-integer(b/2000)
                counts[part]+=1
        assert report['deferred']==[v/100 for v in sums] and counts==report['prior_price']
    p.proof=proof
    return {k:x+3*sig[k+'signal'] for k,x in entry.items()}


def verify274(p,sig):
    def generate():
        for h,z,sc,masks in clock_rows(p):
            yield h,z,sc['A'],[masks[0]]*4
    data=dict(sig)
    for k in 'ABC':
        data[k+'accept']=sig[k+'signal']
    early=ordinary(p,data,generate())['D']
    entry={k:early+3*sig['Dsignal'] for k in 'ABCD'}
    accepted={k:np.zeros_like(early,bool) for k in 'ABC'}
    for d,j in zip(*np.where(sig['Dsignal'])):
        i,t=d+p.first,early[d,j]
        y,o=p.close[i,j],p.open[i,j]
        l,v=p.low[i,j],p.volume[i,j]
        r=next((x for x in range(t-1,t-4,-1) if o[x]>y[x]),None)
        peak=max(range(t-3,t),key=lambda x:l[x]*v[x])
        for a in range(t,t+3):
            if r is not None and not accepted['A'][d,j] and y[a]*2>o[r]+y[r]:
                accepted['A'][d,j]=True
                entry['A'][d,j]=a+1
            if y[a]>o[peak] and not accepted['B'][d,j]:
                accepted['B'][d,j]=True
                entry['B'][d,j]=a+1
        floor=min(l[t-3:t])
        accepted['C'][d,j]=l[t]>=floor and l[t+1]>=floor and y[t+2]>y[t+1]
    for k,m in accepted.items():
        assert np.array_equal(m,sig[k+'accept'])
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        sums=[0,0]
        counts=[0,0]
        for r in book[book['q']>0]:
            d,j=r['day'],r['j']
            o=p.open[p.first+d,j,early[d,j]+p.scenario.delay]
            if np.isfinite(o):
                a,b=(amount(x,int(r['q']),p.scenario.bp) for x in (o,r['o']))
                i=int(d>=p.split)
                counts[i]+=1
                sums[i]+=integer(a)+integer(a/2000)-integer(b)-integer(b/2000)
        assert [x/100 for x in sums]==report['deferred'] and counts==report['prior_price']
    p.proof=proof
    return entry


def verify275(p,sig):
    from .verify_day import observations
    def rows():
        for h,z,s,u in observations(p):
            a,b,c,d=[np.zeros_like(u) for _ in range(4)]
            for i,j in zip(*np.where(u)):
                if i<3:
                    continue
                y=p.close[i,j]
                e=p.close[i-1,j,45]
                if not y[h-1]>=e>y[h+2]:
                    continue
                d[i,j]=True
                lines=p.close[i-3:i,j,1:46]
                a[i,j]=min(np.nan_to_num(y[:h]))>=e and all(lines[-1,39:]>=lines[-2,-1])
                b[i,j]=np.isfinite(y[h-6:h]).all() and any(y[h-6:h]<e)
                changes=sum(int((x<e)!=(w<e)) for path in lines for x,w in zip(path,path[1:]))
                c[i,j]=np.isfinite(lines).all() and changes<=2
            yield h,z,s,(a,b,c,d)
    return filtered(p,sig,rows())
