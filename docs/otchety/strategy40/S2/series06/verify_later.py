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
