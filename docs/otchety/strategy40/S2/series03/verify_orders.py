"""Verify order conditions without invoking the signal generator."""
import numpy as np
import pandas as pd
from .verify import impulses,block,check,validate


def up(p):
    z,s,fall=next(impulses(p))
    x=pd.DataFrame(p.close[:,:,45]).shift()
    band=x.rolling(50)
    return z,s,block(p,fall)&((x>band.mean()+band.std())&(band.std()>0)).values


def verify159(p,sig):
    z,s,e=up(p)
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
        if k=='D':
            assert not sig[k+'anchor'].any()
        else:
            assert np.allclose(sig[k+'anchor'],p.close[p.first:,:,45]*.9986,equal_nan=True)


def verify160(p,sig):
    z,s,e=up(p)
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def legs160(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    assert len(legs)==1+int(key!='D')
    result=[oracle(p,sig,key,legs[0],cfg,funds//2,(46,49,'morning','past'))]
    if len(legs)>1:
        h=dict(sig)
        yes=np.zeros_like(sig[key+'signal'])
        for row in legs[0]:
            if row['q']>0:
                i,j,t=row['day']+p.first,row['j'],row['buy']
                end=p.close[i,j,t]
                yes[row['day'],j]=(key=='A' or (key=='B' and end<row['o']) or
                    (key=='C' and end>row['o'] and end>=p.close[i,j,45]))
        h[key+'accept']=yes
        result.append(oracle(p,h,key,legs[1],cfg,funds//2,(47,49,'morning','past')))
    return audit_sum(p,b,cfg,legs,result)


def recovery(p):
    v=np.log(pd.DataFrame(p.close[:,:,45]).div(p.market[:,45,3],axis=0))
    h=v.shift().rolling(50)
    dev=h.std()
    z=v-h.mean()
    low=(z<-2.5*dev)&(dev>0)
    e=low&low.shift(fill_value=False)&(v.diff()>0)&(v.diff().shift()<=0)
    return z.values,dev.values,block(p,e.values),np.exp(h.mean().values)*p.market[:,45,3,None]


def verify161(p,sig):
    z,s,e,original=recovery(p)
    p.hold=e
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
    for i,j in zip(*np.where(e)):
        price=original[i,j]
        g=p.close[i+1,j,0]
        levels=[price,np.sqrt(price*p.close[i,j,45]),np.sqrt(price*g) if price>g else np.inf]
        for k,r in zip('ABC',levels):
            assert np.isclose(sig[k+'anchor'][i-p.first,j],r,rtol=1.e-12)


def verify162(p,sig):
    z,s,e,_=recovery(p)
    def hist(i,j,k):
        values=p.low[i-40:i,j,k]*p.volume[i-40:i,j,k]
        available=np.isfinite(p.close[i-40:i,j,53]+values)
        return np.median(values[available][-20:]) if available.sum()>=20 else np.nan
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==.5)
    for i,j in zip(*np.where(e)):
        early=hist(i,j,1)>=hist(i,j,8)
        good=p.low[i+1,j,1]*p.volume[i+1,j,1]>=hist(i+1,j,1)
        for k,r in zip('ABCD',[0,0 if early else 8,8 if good else 10,8]):
            assert sig[k+'anchor'][i-p.first,j]==r


def legs162(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    answers=[]
    for leg,k in zip(legs,dict(A='AD',B='BD',C='AC',D='DD')[key]):
        answers.append(oracle(p,sig,k,leg,cfg,funds-2,(46,49,'morning','past')))
    assert np.array_equal(legs[0]['q'],legs[1]['q'])
    for row in legs[0][legs[0]['q']>0]:
        from audit import amount,integer
        paid=amount(row['o'],row['q'],cfg.bp)
        assert 2*(integer(paid)+integer(paid/2000))<=funds[row['day'],row['j']]
    return audit_sum(p,b,cfg,legs,answers)


def verify163(p,sig):
    z,s,e,_=recovery(p)
    p.hold=e
    p.sizing={}
    for delay in (0,1):
        frac={k:np.ones_like(sig[k+'weight']) for k in 'ABCD'}
        for i,j in zip(*np.where(e)):
            def value(t,b):
                return p.low[t,j,b]*p.volume[t,j,b] if p.present[t,j,53] else np.nan
            def history(v):
                q=[a for a in v if np.isfinite(a)]
                return np.median(q[-20:]) if len(q)>=20 else np.nan
            slots=range(i-40,i)
            k=46+delay
            med=history(value(t,k) for t in slots)
            first=history(value(t,8) for t in slots)
            joint=history(np.minimum(value(t-1,k),value(t,8)) for t in slots)
            for key,volume in zip('AB',[first,joint]):
                frac[key][i-p.first,j]=min(1,volume/med) if np.isfinite(volume+med) else 0
            if np.isnan(p.open[i-20:i,j,8]).sum()>=2:
                frac['C'][i-p.first,j]=.5
        p.sizing[delay]=frac
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        live=e[p.first:]
        assert np.allclose(sig[k+'weight'][live],p.sizing[0][k][live])


def legs163(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    h=dict(sig)
    h[key+'weight']=p.sizing[cfg.delay][key]
    records=oracle(p,h,key,legs[0],cfg,funds,(46,49,'hold','past'))
    return audit_sum(p,b,cfg,legs,[records])


def verify164(p,sig):
    z,s,e,_=recovery(p)
    p.hold=e
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
        assert np.allclose(sig[k+'anchor'],p.close[p.first:,:,45],equal_nan=True)


def verify165(p,sig):
    z,s,e=up(p)
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
    for i,j in zip(*np.where(e)):
        last=p.close[i,j,np.flatnonzero(p.present[i,j])[-1]]
        auction,first=p.close[i+1,j,:2]
        price=p.close[i-1,j,45]
        for k,r in zip('ABCD',[1 if auction<last else 8,8 if first<auction else 2,1 if auction>=price else 8,8]):
            assert sig[k+'anchor'][i-p.first,j]==r


def verify166(p,sig):
    from series02.verify import gaps
    x,s,n=up(p)
    g=np.zeros_like(n)
    g[p.first:]=gaps(p)&(p.close[p.first:,:,1]<p.close[p.first:,:,0])
    for k,test in zip('ABCD',[n,n&~g,n&~g,g]):
        check(p,sig,k,x,s,n|g,test)
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def legs166(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    answers=[]
    if key!='D':
        answers.append(oracle(p,sig,key,legs[0],cfg,funds,(46,49,'morning','past')))
    if key!='A':
        available=funds.copy()
        h=dict(sig)
        use=sig['Daccept'].copy()
        if key!='D':
            for t in legs[0]:
                i,j=t['day']+1,t['j']
                if not sig[key+'accept'][i-1,j]:
                    continue
                if key=='C' and t['q'] and t['sell']==55:
                    available[i,j]=min(funds[i,j],funds[i,j]+t['next_net'])
                else:
                    use[i,j]=False
        h[key+'accept']=use
        answers.append(oracle(p,h,key,legs[-1],cfg,available,(2,10,'target','past')))
    for row in legs:
        m=row['q']>0
        for f in ('buy','sell','o','x','q'):
            assert np.array_equal(b[f][m],row[f][m])
    return audit_sum(p,b,cfg,legs,answers)


def verify167(p,sig):
    z,s,n=up(p)
    _,_,fall=next(impulses(p))
    v={k:np.zeros_like(n) for k in 'ABCD'}
    i=p.first
    while i+4<len(n):
        if not n[i].any():
            i+=1
            continue
        v['D'][i]=n[i]
        v['C'][i+1]=n[i]
        v['A'][i+1]=fall[i+1]&~n[i]
        v['B'][i+3]=n[i]&(p.close[i+3,:,45]<p.close[i,:,45])
        i+=5
    for k in v:
        check(p,sig,k,z,s,v['A']|v['B']|v['C']|v['D'],v[k])
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def legs167(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    spec=(46,49,'morning','past')
    answers=[oracle(p,sig,'D',legs[0],cfg,funds,spec)]
    if key!='D':
        h=dict(sig)
        eligible=np.zeros_like(sig[key+'signal'])
        for t in legs[0]:
            if t['q']>0:
                d,j=t['day'],t['j']
                if key=='A':
                    eligible[d+1]=True
                elif key=='B':
                    eligible[d+3,j]=True
                elif t['sell']==55 and min(t['net'],t['next_net'])>0:
                    eligible[d+1,j]=True
        h[key+'accept']=sig[key+'accept']&eligible
        answers.append(oracle(p,h,key,legs[1],cfg,funds,spec))
    for row in legs:
        m=row['q']>0
        for f in ('buy','sell','o','x','q'):
            assert np.array_equal(b[f][m],row[f][m])
    return audit_sum(p,b,cfg,legs,answers)


def verify168(p,sig):
    z,s,e=up(p)
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
        for i,j in zip(*np.where(e)):
            assert sig[k+'anchor'][i-p.first,j]==(8 if p.close[i+1,j,1]<p.close[i+1,j,0] else 2)


def legs168(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    h=dict(sig)
    accept=sig[key+'signal'].copy()
    weights=np.ones_like(accept,float)
    for j in range(accept.shape[1]):
        price=None
        skip=False
        value=peak=0
        cursor=p.first
        for row in b[b['j']==j]:
            d=row['day']
            if price and any(x>=price for x in p.close[cursor:p.first+d+1,j,45]):
                price=None
            if key=='A' and price or key=='C' and skip:
                accept[d,j]=False
            if key=='B' and value<peak:
                weights[d,j]=.5
            value+=int(row['net'])
            peak=max(value,peak)
            skip=row['net']<0 and row['sell']>=62
            if row['net']<0:
                price=row['o']
            cursor=p.first+d+1
    h[key+'accept']=accept
    h[key+'weight']=weights
    v=oracle(p,h,key,legs[0],cfg,funds,(46,49,'morning','past'))
    return audit_sum(p,b,cfg,legs,[v])


def verify169(p,sig):
    z,s,e=up(p)
    masks={k:np.zeros_like(e) for k in 'ABD'}
    for d in np.flatnonzero(e.any(1)):
        js=np.flatnonzero(e[d])
        def liquidity(j):
            amounts=[]
            for k in (46,2,8):
                xs=[p.low[t,j,k]*p.volume[t,j,k] for t in range(d-40,d)
                    if p.present[t,j,53] and p.present[t,j,k]]
                if len(xs)<20:
                    return 0
                amounts.append(np.median(xs[-20:]))
            return min(amounts)
        masks['A'][d,min(js,key=lambda j:z[d,j])]=True
        masks['B'][d,max(js,key=liquidity)]=True
        masks['D'][d,js[0]]=True
    for k in 'ABCD':
        check(p,sig,k,z,s,e,masks.get(k,e))
        w=1/e[p.first:].sum(1,keepdims=True).clip(min=1) if k=='C' else 1
        assert np.all(sig[k+'weight']==w)
        for i,j in zip(*np.where(e)):
            assert sig[k+'anchor'][i-p.first,j]==(8 if p.close[i+1,j,1]<p.close[i+1,j,0] else 2)


def verify170(p,sig):
    from statistics import median
    z,s,n=up(p)
    years=p.calendar.year.to_numpy()
    e=n&(years[:,None]>=2017)
    valid={k:np.zeros_like(n) for k in 'ABC'}
    history=[[] for j in range(e.shape[1])]
    for i,j in zip(*np.where(n)):
        t=8 if p.close[i+1,j,1]<p.close[i+1,j,0] else 2
        if years[i]>=2017:
            for k in 'ABCD':
                assert sig[k+'anchor'][i-p.first,j]==t
            past=history[j]
            initial=[r for d,y,r,c in past if y==2016]
            valid['A'][i,j]=len(initial)>=3 and sum(initial)>.0014*len(initial)
            valid['C'][i,j]=sum(i-252<=d<i-1 for d,y,r,c in past)>=5
            costs={}
            for m,log in enumerate(history):
                xs=[c for d,y,r,c in log if y==years[i]-1]
                if len(xs)>=3:
                    costs[m]=median(xs)
            valid['B'][i,j]=j in costs and costs[j]<=median(costs.values())
        if years[i]<2016 or years[i]!=years[i+1]:
            continue
        x,y,a,f=p.open[i,j,46],p.open[i+1,j,t],p.close[i,j,45],p.close[i+1,j,t-1]
        if np.isfinite(x+y+a+f):
            history[j].append((i,years[i],y/x-1,abs(x/a-1)+abs(y/f-1)+.0014))
    for k in 'ABCD':
        check(p,sig,k,z,s,e,valid.get(k,e))
        assert np.all(sig[k+'weight']==1)


def verify171(p,sig):
    from statistics import median
    z,s,e,_=recovery(p)
    p.hold=np.ones_like(e)
    orders={k:np.zeros_like(e) for k in 'ABDT'}
    history=[]
    for i in np.flatnonzero(e.any(1)):
        if i+6<len(e):
            orders['A'][i]=e[i]
            orders['D'][i+5]=e[i]
        if len(history)>=5:
            end=i+int(np.ceil(median(np.diff(history[-5:]))))
            if end+1<len(e):
                for j in np.flatnonzero(e[i]):
                    if all(abs(t-end)>1 for t in np.flatnonzero(orders['T'][:,j])):
                        orders['B'][i,j]=orders['T'][end,j]=True
        history.append(i)
    v=np.log(pd.DataFrame(p.close[:,:,45]).div(p.market[:,45,3],axis=0))
    u=((v.diff()<=0)&(z<-2.5*s)&(s>0)).shift(fill_value=False)
    orders['C']=orders['U']=block(p,u.values)
    for k,a in orders.items():
        check(p,sig,k,z,s,a,a&e if k=='C' else a)
        assert np.all(sig[k+'weight']==1)


def verify172(p,sig):
    from k12dev import NAMES
    x,s,e=next(impulses(p))
    p.hold=np.ones_like(e)
    masks={k:np.zeros_like(e) for k in 'ABCDTU'}
    for sector in ('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM'):
        js=sorted(NAMES.index(h) for h in sector.split())
        free=p.first
        for t in np.flatnonzero(e[:-1,js].any(1)):
            if t<free:
                continue
            early={j:np.log(p.close[t,j,39]/p.close[t-1,j,45]) for j in js}
            cash={}
            for j in js:
                xs=[p.low[d,j,46]*p.volume[d,j,46] for d in range(t-40,t)
                    if p.present[d,j,53] and p.present[d,j,46]]
                cash[j]=np.median(xs[-20:]) if len(xs)>=20 else np.nan
            if not all(np.isfinite(early[j]+x[t,j]+cash[j]) and cash[j]>0 for j in js):
                continue
            free=t+2
            top=sorted(js,key=lambda j:-cash[j])[:2]
            xs=sorted(js,key=lambda j:x[t,j])
            for keys,ids in zip(['AD','BT','CU'],[xs,[j for j in xs if j in top],sorted(js,key=early.get)]):
                for k,j in zip(keys,ids):
                    masks[k][t,j]=True
    for k,a in masks.items():
        check(p,sig,k,x,s,a)
        assert np.all(sig[k+'weight']==1)


def verify173(p,sig):
    z,s,e=up(p)
    masks={k:np.zeros_like(e) for k in 'ABC'}
    clear=-1
    busy=-2
    for i in range(len(e)):
        js=np.flatnonzero(e[i])
        if not len(js):
            clear=i
            continue
        masks['C'][i,js]=len(js)==1 or clear>busy
        if len(js)>1:
            busy=i
        else:
            j=js[0]
            x=np.delete(z[i-120:i+1],j,axis=1)
            w=[max(v)-min(v) if len(v)>=12 else np.nan for v in (r[np.isfinite(r)] for r in x)]
            past=[a for a in w[:-1] if np.isfinite(a)]
            masks['A'][i,j]=len(past)>=60 and w[-1]<np.median(past[-60:])
        h=p.market[i,39,3]
        masks['B'][i,js]=h<p.market[i-1,45,3] and h<p.market[i,45,3]
        for j in js:
            for k in 'ABCD':
                assert sig[k+'anchor'][i-p.first,j]==(8 if p.close[i+1,j,1]<p.close[i+1,j,0] else 2)
    for k in 'ABCD':
        check(p,sig,k,z,s,e,masks.get(k,e))
        assert np.all(sig[k+'weight']==1)
