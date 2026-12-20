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


def neighbors():
    from series04.verify_path import sectors
    return {j:sorted(set(g)-{j}) for g in sectors() for j in g}


def sector_proof(p,sig,rows):
    groups=neighbors()
    entry=filtered(p,sig,rows)
    prior=p.proof
    recovered={}
    def proof(key,book,report):
        prior(key,book,report)
        n=np.zeros(2,int)
        cost=np.zeros(2)
        gain=np.zeros(2)
        for r in book[book['q']>0]:
            start=r['day']+p.first
            h,u=divmod(r['sell'],54)
            prices=p.open
            group=groups[r['j']]
            assert r['j'] not in group
            move=sum(prices[start+h,j,u]/prices[start,j,r['buy']]-1 for j in group)/len(group)
            if np.isfinite(move):
                t=int(r['day']>=p.split)
                n[t]+=1
                cost[t]+=r['debit']
                gain[t]+=int(r['net'])-move*r['debit']
        assert list(n)==report['tracked'] and list(cost/100)==report['peer_debit']
        assert np.allclose(gain/100,report['peers'],rtol=0,atol=1.e-6)
        recovered[key]=gain,cost,report
        if len(recovered)==4:
            g,c,_=recovered['D']
            for a,b,v in recovered.values():
                delta=(a/b.clip(min=1)-g/c.clip(min=1))*np.minimum(c,b)
                assert np.allclose(delta/100,v['sector'],rtol=0,atol=1.e-6)
            recovered.clear()
    p.proof=proof
    return entry


def verify276(p,sig):
    from check_signals import robust
    from series02.verify import old_median
    groups=neighbors()
    def rows():
        for h,z,sc,masks in clock_rows(p):
            x=np.log(p.market[:,h+2,3:4]/p.market[:,h,0:1])
            r=z-x
            sd=robust(x)
            v=robust(r)
            valid=masks[0]&(sd>0)&(abs(x-old_median(x))<=3*sd)&(v>0)&np.isfinite(z.sum(1,keepdims=True))
            d=np.zeros_like(valid)
            a=(r<0)&(r<old_median(r)-3*v)
            b,c=d.copy(),d.copy()
            for i,j in zip(*np.where(valid)):
                if j in groups:
                    d[i,j]=True
                    sector=np.mean(z[i,groups[j]])
                    b[i,j]=z[i,j]<np.median(np.delete(z[i],j))
                    c[i,j]=z[i,j]<sector and np.sign(sector)==np.sign(x[i,0])!=0
            yield h,z,sc['A'],(a,b,c,d)
    return sector_proof(p,sig,rows())


def verify277(p,sig):
    from check_signals import robust
    from series02.verify import old_median
    groups=neighbors()
    def rows():
        for h,z,sc,masks in clock_rows(p):
            x=np.log(p.market[:,h+2,3:4]/p.market[:,h,0:1])
            i=np.log(p.market[:,h-1,3]/p.market[:,h-3,0])
            sigma=robust(x)[:,0]
            prev=p.close[:,:,h-3:h]
            ok=np.isfinite(z).all(1)&np.isfinite(prev).all((1,2))&(sc['A']>0).all(1)
            use=ok&np.isfinite(x[:,0]+i)&(sigma>0)
            a,b,c,d=[np.zeros_like(z,bool) for _ in range(4)]
            severe=z<old_median(z)-3*sc['A']
            for row,j in zip(*np.where(masks[0]&use[:,None])):
                if j not in groups:
                    continue
                d[row,j]=True
                others=sorted(set(range(17))-{j})
                n=sum(severe[row,k] and z[row,k]<0 for k in others)
                up=sum(z[row,k]>0 for k in others)
                down=sum(prev[row,k,2]<p.open[row,k,h-3] for k in others)
                a[row,j]=n==0 and up>8
                b[row,j]=n>0 and abs(x[row,0])<=sigma[row]
                c[row,j]=down>8 and up>8
            yield h,z,sc['A'],(a,b,c,d)
    entry=sector_proof(p,sig,rows())
    prior=p.proof
    def proof(key,book,report):
        from collections import Counter
        prior(key,book,report)
        a=book[book['q']>0]
        days=Counter(a['day'])
        both=[r for r in a if days[r['day']]>1]
        assert report['related_net']==sum(int(r['net']) for r in both)/100
        assert report['related']==len(both) and report['crowded']==sum(n>1 for n in days.values())
    p.proof=proof
    return entry


def verify278(p,sig):
    groups=neighbors()
    def rows():
        for h,z,sc,masks in clock_rows(p):
            a,b,c,d=[np.zeros_like(z,bool) for _ in range(4)]
            for i,j in zip(*np.where(masks[0])):
                if j not in groups:
                    continue
                names=groups[j]
                series=p.market[i]
                if not np.isfinite(series[[h-3,h],0]).all() or not np.isfinite(series[[h-1,h,h+2],3]).all():
                    continue
                if not np.isfinite(p.close[i,[j,*names],h-3:h+3]).all():
                    continue
                d[i,j]=True
                def before(k):
                    return np.log(p.close[i,k,h-1]/p.open[i,k,h-3])
                q=sum(before(k) for k in names)
                r=sum(z[i,k] for k in names)
                a[i,j]=before(j)>=0 and q<0<r
                b[i,j]=before(j)<0 and q>=0>r
                tail=p.close[i,:,h+2]/p.close[i,:,h]
                c[i,j]=tail[j]<1 and sum(np.log(tail[k]) for k in names)>0 and series[h+2,3]>series[h,3]
            yield h,z,sc['A'],(a,b,c,d)
    return sector_proof(p,sig,rows())


def verify279(p,sig):
    from .verify_day import observations
    prev=np.log(p.close[:,:,45]/p.market[:,45,3,None])
    def rows():
        for h,z,sc,valid in observations(p):
            d=valid&(p.market[:,h+2,3:4]>p.market[:,h,0:1])
            a,b,c=[np.zeros_like(d) for _ in range(3)]
            for i,j in zip(*np.where(d)):
                if i<50:
                    continue
                x=prev[i-50:i,j]
                m=sum(x)/50
                s=(sum((x-m)**2)/49)**.5
                if not s>0:
                    continue
                today=np.log(p.close[i,j,:h+3]/p.market[i,:h+3,3])
                a[i,j]=x[-1]>max(m,x[-6])
                b[i,j]=max(x[-5:])<m and x[-2]<x[-1]<today[h+2]<m
                early=today[1:7]
                c[i,j]=(np.isfinite(early).all() and max(x[-1],today[h+2])<m-s<=max(early))
            yield h,z,sc,(a,b,c,d)
    return filtered(p,sig,rows())


def verify280(p,sig):
    from statistics import median
    def rows():
        t=np.sum(p.volume[:,:,1:43]*p.low[:,:,1:43],axis=-1)
        move=abs(np.log(p.close[:,:,42]/p.open[:,:,1]))
        for h,z,sc,masks in clock_rows(p):
            d=masks[0]
            a,b,c=[np.zeros_like(d) for _ in range(3)]
            for i,j in zip(*np.where(d)):
                data=[(t[l,j],move[l,j]) for l in range(max(0,i-60),i) if np.isfinite(t[l,j])]
                if len(data)<26 or not np.isfinite(t[i-1,j]):
                    continue
                x,y=zip(*data[-26:])
                m,r=median(x[:20]),median(y[:20])
                a[i,j]=sum(u<m for u in x[-5:])>=3
                b[i,j]=all(u<m for u in x[20:25]) and x[25]>=m
                c[i,j]=x[25]>m and y[25]<r<abs(z[i,j])
            yield h,z,sc['A'],(a,b,c,d)
    entry=filtered(p,sig,rows())
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        cost=sum(int(r['debit']) for r in book)
        profit=sum(int(r['net']) for r in book)
        assert cost/100==report['debit'] and abs(10000*profit/max(1,cost)-report['earned_bp'])<1.e-8
    p.proof=proof
    return entry


def verify281(p,sig):
    groups=neighbors()
    def rows():
        for h,z,sc,masks in clock_rows(p):
            a,b,c,d=[np.zeros_like(z,bool) for _ in range(4)]
            for i,j in zip(*np.where(masks[0])):
                if j not in groups or i==0:
                    continue
                y=p.close[i,j]
                e=p.close[i-1,j,45]
                g=y[0]
                if not np.isfinite(e+g):
                    continue
                d[i,j]=True
                a[i,j]=g>e>y[h+2] and all(y[1:h]>=e)
                b[i,j]=y[h+2]<g<e and all(y[1:h]<e) and any(y[1:h]>g)
                names=groups[j]
                def ratio(k):
                    return sum(p.close[i,u,k]/p.close[i-1,u,45] for u in names)/len(names)
                c[i,j]=(g<e and all(y[h+2]<y[:h+2]) and ratio(0)<1 and
                        ratio(h-1)<ratio(h)<ratio(h+1)<ratio(h+2)<=1)
            yield h,z,sc['A'],(a,b,c,d)
    entry=sector_proof(p,sig,rows())
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        a,b=[0.,0.],[0,0]
        for r in book[book['q']>0]:
            u=int(r['day']>=p.split)
            a[u]+=r['q']*(r['o']-p.close[p.first+r['day'],r['j'],0])
            b[u]+=int(r['net'])
        assert np.allclose(report['before'],a,rtol=0,atol=1.e-6)
        assert [x/100 for x in b]==report['earned']
    p.proof=proof
    return entry
