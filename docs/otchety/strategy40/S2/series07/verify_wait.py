"""Reconstruct every assigned hour and fixed amount. Compare the trades using rationals."""
from fractions import Fraction
import numpy as np
from series06.verify_day import clock_rows
from series04.verify import reserve
from audit import integer,amount


def base(p):
    shape=p.close.shape[:2]
    assigned=np.zeros(shape,int)
    values=[np.full(shape,np.nan) for _ in range(3)]
    for slot,y,s,masks in clock_rows(p):
        hit=(assigned==0)&masks[0]
        assigned[hit]=slot+3
        for array,target in zip(values,[p.open[:,:,slot],y,s['A']]):
            array[hit]=target[hit]
    active=reserve(p,assigned>0,4)
    return active,assigned,values


def protect(p,sig,src,keys,selection,refs):
    active,h,values=src
    entry={}
    for key in keys:
        choices=np.full(h.shape,2)
        accepted=np.zeros(h.shape,bool)
        for i,j in zip(*np.where(active)):
            target,allow=selection(key,i,j,h[i,j])
            assert h[i,j]<=target<=51
            choices[i,j]=target
            accepted[i,j]=allow and (key=='D' or np.isfinite(p.close[i,j,target-1]))
        start=p.first
        entry[key]=choices[start:]
        assert np.array_equal(active[start:],sig[key+'signal'])
        assert np.array_equal(accepted[start:],sig[key+'accept'])
        for name,val in zip(('reference','shock','scale'),values):
            assert np.allclose(np.where(active,val,np.nan)[start:],sig[key+name],atol=1.e-12,rtol=0,equal_nan=True)
        assert np.isposinf(sig[key+'target']).all()
        assert (sig[key+'weight']==1).all() and (sig[key+'anchor']==224).all()
    def submitted(row,key,i,j,k,money,lot,cfg):
        e=entry[key][i-p.first,j]
        assert e+cfg.delay==k
        cap=Fraction(str(p.close[i,j,e-1]))*201/200
        q=lot*(money//(cap*lot*Fraction(10000+cfg.bp,10000)))
        assert float(cap)==row['guard'] and q==row['posted']
        o=p.open[i,j,k]
        reason=('sub_lot' if not q else 'no_open' if not np.isfinite(o)
                else 'guard' if Fraction(str(o))>cap else '')
        if reason:
            assert row['status']==reason
            return None
        assert row['route']=='market'
        return o,q
    p.submitted=submitted
    def proof(key,book,r):
        a=book if key=='D' else book[np.isin(book['status'],['filter','no_budget'])]
        assert not a['posted'].any() and not a['guard'].any()
        assert r['refused']==sum(book['status']=='guard') and r['no_open']==sum(book['status']=='no_open')
        assert r['unposted']==sum(book['status']=='filter') and r['debit']==sum(book['debit'])/100
    p.proof=proof
    def matches(books,rep,cfg):
        for k,r in refs.items():
            confirm(p,books[k],books[r],rep[k],cfg)
    p.prove_pairs=matches
    return entry


def confirm(p,x,y,r,cfg):
    grouped={z:[0,0] for z in ('quote','size','plus','minus','clean','extra_left',
                                'extra_right','clean_pairs','paired_raw','shifted')}
    assert len(x)==len(y)
    for a,b in zip(x,y):
        assert (a['day'],a['j'])==(b['day'],b['j'])
        m=int(a['day']>=p.split)
        if a['q'] and b['q']:
            assert a['x']==b['x'] and a['sell']==b['sell']
            grouped['paired_raw'][m]+=1
            grouped['shifted'][m]+=int(a['buy']!=b['buy'])
            def cost(row):
                val=amount(row['o'],int(min(a['q'],b['q'])),0 if row['route']=='limit' else cfg.bp)
                return integer(val)+integer(val/2000)
            quote=cost(b)-cost(a)
            grouped['quote'][m]+=quote
            net=int(a['net']-b['net'])
            grouped['size'][m]+=net-quote
            if not (a['over_in'] or b['over_in'] or a['over_out'] or b['over_out']):
                grouped['clean'][m]+=net
                grouped['clean_pairs'][m]+=1
        elif a['q']:
            grouped['plus'][m]+=int(a['net'])
            grouped['extra_left'][m]+=1
        elif b['q']:
            grouped['minus'][m]+=int(b['net'])
            grouped['extra_right'][m]+=1
    for name,v in grouped.items():
        factor=100 if name in ('quote','size','plus','minus','clean') else 1
        assert [x/factor for x in v]==r[name]


def verify298(p,sig):
    def when(key,i,j,h):
        return dict(A=h+6,B=46,C=51,D=h,T=h)[key],True
    return protect(p,sig,base(p),'ABCDT',when,dict(A='T',B='T',C='T',T='D'))


def verify299(p,sig):
    from statistics import median
    def when(key,i,j,h):
        return dict(A=h+6,B=46,C=51,D=h,T=h,U=h+6,V=46,W=51)[key],True
    entry=protect(p,sig,base(p),'ABCDTUVW',when,dict(A='U',B='V',C='W',T='D'))
    def amount_limit(k,i,j,cfg,normal):
        if k not in 'ABC':
            return normal
        x=p.high if cfg.upper else p.low
        stops=[entry['T'][i-p.first,j]+cfg.delay]
        if k=='C':
            stops.append(46+cfg.delay)
        for h in stops:
            amounts=[x[t,j,h]*p.volume[t,j,h] for t in range(i-40,i)
                     if np.isfinite(x[t,j,h]+p.close[t,j,-1])]
            if len(amounts)<20:
                return 0
            normal=min(normal,Fraction(str(median(amounts[-20:]))))
        return normal
    p.verify_ceiling=amount_limit
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in zip('ABC','UVW'):
            confirm(p,b[k],b['T'],v[k]['original'],cfg)
            assert v[k]['debit_saved']==(sum(b[r]['debit'])-sum(b[k]['debit']))/100
            assert v[k]['loss']==(sum(b[r]['net'])-sum(b[k]['net']))/100
    p.prove_pairs=prove
    return entry


def verify300(p,sig):
    from check_signals import robust
    from series02.verify import old_median
    c=p.close[:,:,45]
    y=np.full(c.shape,np.nan)
    y[1:]=np.log(c[1:]/c[:-1])
    s,m=robust(y),old_median(y)
    src=base(p)
    deep=np.zeros_like(src[0])
    def when(key,i,j,h):
        if key in 'DT':
            return h,True
        if key=='U':
            return 46,True
        x=np.log(p.close[i,j,h-1]/c[i-1,j])
        good=np.isfinite(x+s[i,j]+m[i,j])
        low=deep[i,j]=s[i,j]>0 and x<min(0,m[i,j]-2*s[i,j])
        if key=='A':
            return (46 if low else h),good
        if key=='B':
            return (h if low else 46),good
        return (51 if low else h),good and (not low or p.close[i,j,50]>=c[i,j])
    entry=protect(p,sig,src,'ABCDTU',when,dict(A='T',B='T',C='T',T='D'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in b.items():
            mask=deep[p.first+r['day'],r['j']]
            assert sum(r['net'][mask])/100==v[k]['deep_net']
            if k in 'ABC':
                confirm(p,r,b['U'],v[k]['evening'],cfg)
    p.prove_pairs=prove
    return entry


def against_hour(p,sig,src,when):
    entry=protect(p,sig,src,'ABCDTU',when,dict(A='U',B='U',C='U',T='D'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            confirm(p,b[k],b['T'],v[k]['original'],cfg)
            hours=[0]*6
            for r,t in zip(b[k],b['T']):
                if r['status']!='filter':
                    hours[int(r['buy']-t['buy'])-1]+=1
            assert v[k]['hours']==hours
    p.prove_pairs=prove
    return entry


def verify301(p,sig):
    def when(key,i,j,h):
        if key in 'DT':
            return h,True
        if key=='U':
            return h+6,True
        for t in range(h,h+6):
            if key=='A':
                yes=p.close[i,j,t]>p.high[i,j,t-1]
            elif key=='B':
                yes=p.close[i,j,t]>p.open[i,j,t] and p.market[i,t,0]>p.market[i,t,3]
            else:
                x,y,z=p.low[i,j,t-2:t+1]
                yes=x<y<z
            if yes:
                return t+1,True
        return h+6,False
    return against_hour(p,sig,base(p),when)


def subset(p,sig,decision):
    src=base(p)
    missing={k:0 for k in 'ABC'}
    def when(k,i,j,h):
        if k in 'DT':
            return h,True
        if k=='U':
            return h+6,True
        flag=decision(k,i,j,h)
        missing[k]+=int(flag is None)
        return h+6,bool(flag)
    entry=against_hour(p,sig,src,when)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            assert missing[k]==v[k]['incomplete']
            kept=b[k]['q']>0
            assert np.array_equal(b['U'][kept],b[k][kept])
            dropped=b['U'][~kept]
            assert v[k]['lost_turn']==sum(int(r['debit']+r['credit']) for r in dropped)/100
    p.prove_pairs=prove
    return entry


def verify302(p,sig):
    def decision(k,i,j,h):
        y=p.close[i,j]
        late=y[h+5]
        if k=='A':
            if np.isfinite(y[1:h+6]).all():
                return not all(late<x for x in y[1:h+5])
        if k=='B':
            values=[p.close[i-1,j,45],p.close[i-26,j,45],late,y[h-1]]
            if np.isfinite(values).all():
                prev,start,actual,base_price=map(lambda x:Fraction(str(x)),values)
                return actual/base_price>min(Fraction(1),start/prev)
        if k=='C':
            changes=[y[t+2]-p.open[i,j,t] for t in (h,h+3)]
            if np.isfinite(changes).all():
                return max(changes)>=0
        return None
    return subset(p,sig,decision)


def verify303(p,sig):
    def decision(k,i,j,h):
        cash=[]
        for t in range(h-3,h+6,3):
            total=0
            for u in range(t,t+3):
                low,vol=p.low[i,j,u],p.volume[i,j,u]
                if not (low>0 and vol>0):
                    return None
                total+=Fraction(str(low))*Fraction(str(vol))
            cash.append(total)
        if k=='A':
            return cash[2]<cash[1]
        if k=='B':
            return cash[2]<cash[0] and p.close[i,j,h+5]<p.close[i,j,h-1]
        gains=[Fraction(str(p.close[i,j,t+2]))/Fraction(str(p.open[i,j,t])) for t in (h,h+3)]
        return cash[2]<=cash[1] or gains[1]>=min(1,gains[0])
    entry=subset(p,sig,decision)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            money,count=[0,0],[0,0]
            for a,r in zip(b[k],b['U']):
                if not a['q'] and r['q'] and not (r['over_in'] or r['over_out']):
                    m=int(r['day']>=p.split)
                    money[m]-=int(r['net'])
                    count[m]+=1
            assert v[k]['absent']==count and v[k]['removed']==[x/100 for x in money]
    p.prove_pairs=prove
    return entry
