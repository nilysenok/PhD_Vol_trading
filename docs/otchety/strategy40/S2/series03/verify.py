"""Independent evening observations and replay of aggregate position checks."""
import json
import numpy as np
import pandas as pd
from check_signals import robust
from series02.verify import old_median
from k12dev import TEMP


def impulses(p,slot=45):
    e=pd.DataFrame(p.close[:,:,slot])
    m=pd.Series(p.market[:,slot,3])
    x=np.log(e/e.shift())
    residual=x.sub(np.log(m/m.shift()),axis=0)
    y=np.log(e/p.open[:,:,1])
    for i,r in enumerate((x,residual,y)):
        z=r.to_numpy()
        s=robust(z)
        event=(s>0)&(z<0)&(z<old_median(z)-2*s)
        if i==1:
            event&=(e<e.shift()).to_numpy()
        yield z,s,event


def block(p,e):
    used=np.zeros_like(e)
    for j in range(e.shape[1]):
        first=p.first
        for t in np.flatnonzero(e[:-1,j]):
            if t>=first:
                used[t,j]=True
                first=t+2
    return used


def check(p,sig,k,z,s,e,a=None,slot=45):
    for attr,w in [('signal',e),('accept',e if a is None else a)]:
        assert np.array_equal(sig[k+attr],w[p.first:])
    for name,val in [('reference',p.close[:,:,slot]),('shock',z),('scale',s)]:
        assert np.allclose(sig[k+name],val[p.first:],equal_nan=True,rtol=0,atol=1.e-12)
    assert np.isposinf(sig[k+'target']).all()


def verify138(p,sig):
    p.hold=np.ones_like(p.present[:,:,0])
    for (k,d),(z,s,e) in zip(zip('ABC','DTU'),impulses(p)):
        for t in (k,d):
            check(p,sig,t,z,s,block(p,e))
            assert (sig[t+'weight']==1).all()


def validate(name,n):
    dest=TEMP/name
    r=json.loads((dest/'summary.json').read_text())
    assert r['number']==n
    with np.load(dest/'signals.npz') as data:
        rates=data['rf']
    for sc,t in r['scenarios'].items():
        with np.load(dest/(sc+'.npz')) as file:
            books=dict(file)
        for k in 'ABC':
            v=t['extra'][k]
            rows=books[k]
            overnight=rows[rows['sell']>=54]
            cost=sum(x['debit']*rates[x['day']+1]/100 for x in overnight)
            assert abs(cost-v['interest'])<1e-6
            assert len(overnight)==v['count']
            assert round(v['second']*100)==sum(int(x['next_net']) for x in overnight)
            assert round(v['first']*100)==sum(int(x['net']-x['next_net']) for x in overnight)
            booked={(x['day'],x['j']):x['buy'] for x in rows if x['q']>0}
            for r in overnight:
                buy=booked.get((r['day']+1,r['j']))
                if buy is not None:
                    from book import SCENARIOS
                    due=1+SCENARIOS[sc].delay if n==177 else 1
                    assert n in (166,167,177) and k=='C' and due==r['sell']-54<buy
        if n==138:
            for a,d in zip('ABC','DTU'):
                assert r['spec'][a]==[46,49,'hold','past'] and r['spec'][d]==[46,49,'target','past']
                assert len(books[a])==len(books[d])
                for x,y in zip(books[a],books[d]):
                    assert all(x[s]==y[s] for s in ('debit','o','q','buy','day','j'))
        if n==139:
            for a,d in zip('ABC','DTU'):
                assert r['spec'][a]==[46,49,'hold','past'] and r['spec'][d]==[1,8,'target','past']
                early={(v['day']+1,v['j']):v for v in books[a]}
                for u in books[d]:
                    v=early.pop((u['day'],u['j']))
                    if min(v['q'],u['q'])>0:
                        assert v['sell']==54+u['sell'] and v['x']==u['x']
                assert not early


def verify139(p,sig):
    p.hold=np.ones_like(p.present[:,:,0])
    for (k,d),(z,s,e) in zip(zip('ABC','DTU'),impulses(p)):
        f=block(p,e)
        check(p,sig,k,z,s,f)
        for field in ('signal','accept','reference','anchor','shock','scale'):
            assert np.allclose(sig[k+field][:-1],sig[d+field][1:],equal_nan=True)
        assert not sig[d+'signal'][0].any()
        assert np.isposinf(sig[d+'target']).all()
        assert (sig[d+'weight']==1).all() and (sig[k+'weight']==1).all()
        # No shift in submitted evening quantities from the next session.


def verify140(p,sig):
    z,s,e=list(impulses(p))[1]
    v=block(p,e)
    for k in 'ABCD':
        check(p,sig,k,z,s,v)
        assert np.all(sig[k+'weight']==1)
    for i,j in zip(*np.where(v)):
        last=p.close[i,j,np.flatnonzero(p.present[i,j])[-1]]
        auction,first=p.close[i+1,j,:2]
        for k,r in zip('ABCD',[0,1 if auction>last else 8,2 if first<auction else 8,8]):
            assert sig[k+'anchor'][i-p.first,j]==r


def subset(p,sig,z,s,schedule,masks):
    for k,test in zip('ABCD',list(masks)+[schedule]):
        check(p,sig,k,z,s,schedule,schedule&test)
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def verify141(p,sig):
    z,s,neg=next(impulses(p))
    m=old_median(z)
    eligible=np.zeros(z.shape,bool)
    fifth=eligible.copy()
    for j in range(z.shape[1]):
        eligible[p.first+(-2*j)%5:-1:5,j]=True
        fifth[p.first+(-2*j)%25:-1:25,j]=True
    ok=eligible&np.isfinite(z)&(s>0)
    subset(p,sig,z,s,ok,(neg,(z>m+2*s)&(z>0),fifth&(z<=m+s)&(z>=m-s)))


def verify142(p,sig):
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    tests=[np.zeros_like(base) for _ in 'ABC']
    for i,j in zip(*np.where(base)):
        a=np.delete(z[i],j)
        ok=a[np.isfinite(a)]
        if len(ok)<12:
            base[i,j]=False
            continue
        r=np.mean(ok<0)
        tests[0][i,j]=r>=2/3
        tests[1][i,j]=1/3<r<2/3
        tests[2][i,j]=r<=1/3 and np.mean(ok>0)>.5
    subset(p,sig,z,s,base,tests)


def verify143(p,sig):
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    tests=[np.zeros_like(base) for _ in 'ABC']
    for i,j in zip(*np.where(base)):
        seq=p.low[i,j,1:46]
        if np.isnan(seq).any():
            base[i,j]=False
        elif seq.argmin()<12:
            tests[1][i,j]=True
        elif seq.argmin()>=39:
            retrace=p.close[i,j,39]**2>=seq[:39].min()*p.close[i-1,j,45]
            tests[2 if retrace else 0][i,j]=True
    subset(p,sig,z,s,base,tests)


def verify144(p,sig):
    z,s,fall=next(impulses(p))
    base=block(p,fall)&p.present[:,:,1:46].all(2)
    tests=[np.zeros_like(base) for _ in 'ABC']
    for i,j in zip(*np.where(base)):
        seq=np.column_stack([p.open[i,j,1:46],p.close[i,j,1:46]]).ravel()
        loss=np.maximum(0,-np.diff(np.log(np.r_[p.close[i-1,j,45],seq])))
        h,jumps=loss[1::2],loss[::2]
        t=1 if jumps.sum()>=h.sum() else 0 if h.max()<h.sum()/3 else 2
        tests[t][i,j]=True
    subset(p,sig,z,s,base,tests)


def verify145(p,sig):
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    tests=[np.zeros_like(base) for _ in 'ABC']
    for i,j in zip(*np.where(base)):
        rates=[]
        for start in [34,40]:
            w=slice(start,start+6)
            values=(p.low[i-40:i+1,j,w]*p.volume[i-40:i+1,j,w]).sum(1)
            hist=pd.Series(values[:-1]).dropna().tail(20)
            rates.append(values[-1]/hist.median() if len(hist)==20 else np.nan)
        x,y=rates
        if not np.isfinite(x+y) or not p.close[i,j,45]<p.close[i,j,39]:
            base[i,j]=False
        else:
            tests[0][i,j]=y<=x and y<1
            tests[1][i,j]=y>x>=1
            tests[2][i,j]=y>=1>x
    subset(p,sig,z,s,base,tests)


def verify146(p,sig):
    sl=slice(19,40)
    v=p.volume[:,:,sl]
    c=(p.high[:,:,sl]+p.low[:,:,sl]+p.close[:,:,sl])/3
    a=pd.DataFrame((c*v).sum(2))
    b=pd.DataFrame(v.sum(2))
    last=v.copy()
    gate=np.median(p.volume[:,:,1:21],axis=2)
    changed=np.zeros_like(gate,bool)
    for i in reversed(range(21)):
        take=(v[:,:,i]>=gate)&~changed
        last[:,:,i][take]=0
        changed|=take
    last[~np.isfinite(gate)]=np.nan
    prices=[(a/b).values,(a.rolling(5).sum()/b.rolling(5).sum()).values,
            (last*c).sum(2)/last.sum(2),c.mean(axis=2)]
    data=[np.log(p.close[:,:,45]/price) for price in prices]
    scales=[robust(z) for z in data]
    ok=np.all(np.isfinite(data)&(np.array(scales)>0),axis=0)
    for k,z,s in zip('ABCD',data,scales):
        e=block(p,ok&(z<0)&(z<old_median(z)-2*s))
        check(p,sig,k,z,s,e)
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def verify147(p,sig):
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    tests=[np.zeros_like(base) for _ in 'ABC']
    for i,j in zip(*np.where(base)):
        lo=p.low[i-5:i+1,j,1:46].min(axis=1)
        hi=p.high[i-5:i+1,j,1:46].max(axis=1)
        if not np.isfinite(lo+hi).all():
            base[i,j]=False
            continue
        tests[0][i,j]=lo[4]<=hi[5]
        tests[1][i,j]=lo[5]<lo[4]<=p.close[i,j,45]<=hi[4]
        tests[2][i,j]=max(lo)<=min(hi)
    subset(p,sig,z,s,base,tests)


def verify148(p,sig):
    z,s,_=next(impulses(p))
    prev=pd.DataFrame(p.close[:,:,45]).shift().values
    edge=old_median(z)-2*s
    x=np.log(p.close[:,:,39]/prev)
    mid=np.log(p.close[:,:,42]/prev)
    e=block(p,(x<0)&(x<edge)&(s>0))
    final=e&(z<0)&(z<edge)
    for k,w in zip('ABCD',[e,final,final&(mid<0)&(mid<edge),e]):
        check(p,sig,k,x,s,e,w,39)
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def verify149(p,sig):
    z,s,_=next(impulses(p))
    prev=pd.DataFrame(p.close[:,:,45]).shift().values
    edge=old_median(z)-2*s
    hi,lo,c=p.high[:,:,45],p.low[:,:,45],p.close[:,:,45]
    for k,v in zip('ABCD',[(hi+lo+c)/3,(hi+lo)/2,hi,c]):
        x=np.log(v/prev)
        e=block(p,(x<0)&(x<edge)&(s>0))
        check(p,sig,k,x,s,e)
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def verify150(p,sig):
    from k12dev import NAMES
    names=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    sectors=[set(map(NAMES.index,a.split())) for a in names]
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    tests=[np.zeros_like(base) for _ in 'ABC']
    for i,j in zip(*np.where(base)):
        r=p.close[i,:,45]/p.close[i,:,39]
        group=next((v-{j} for v in sectors if j in v),None)
        r[j]=np.nan
        m=p.market[i,45,3]/p.market[i,39,3]
        n=np.isfinite(r).sum()
        if not group or n<12 or not np.isfinite(m+sum(r[h] for h in group)):
            base[i,j]=False
        else:
            tests[0][i,j]=m>1
            tests[1][i,j]=(r>1).sum()>n/2
            tests[2][i,j]=sum(np.log(r[h]) for h in group)>0 and m<=1
    subset(p,sig,z,s,base,tests)


def verify151(p,sig):
    a,b,_=impulses(p)
    ok=(a[0]<0)&(a[1]>0)&(b[1]>0)&np.isfinite(a[0]+b[0])
    for (k,d),(z,v,_) in zip(zip('ABC','DTU'),[a,b,a]):
        g=(z-old_median(z))/np.where(v>0,v,np.nan)
        l=np.zeros_like(ok)
        h=l.copy()
        prior=set()
        for i in range(p.first,len(ok)-1):
            signs=np.sign(p.close[i,:,45]-p.close[i,:,39]) if k=='C' else np.ones(z.shape[1])
            row=sorted((g[i,j],j) for j in np.flatnonzero(ok[i]) if j not in prior and abs(signs[j])>0)
            prior=set()
            if row and row[0][0]<-2:
                first=row[0][1]
                for _,j in row[1:]:
                    if signs[j]==signs[first]:
                        l[i,first]=h[i,j]=True
                        prior={first,j}
                        break
        for key,w in ((k,l),(d,h)):
            check(p,sig,key,z,v,l|h,w)
            assert not sig[key+'anchor'].any() and np.all(sig[key+'weight']==1)


def verify152(p,sig):
    p.hold=np.ones_like(p.present[:,:,0])
    v=np.log(pd.DataFrame(p.close[:,:,45]).div(p.market[:,45,3],axis=0))
    h=v.shift().rolling(50)
    dev=h.std()
    z=v-h.mean()
    valid=(dev>0)&v.notna()
    low=(z<-2.5*dev)&valid
    first=low&(valid&~low).shift(fill_value=False)
    again=low&low.shift(fill_value=False)
    masks=[first,again&next(impulses(p))[2]&(v.diff()<0),again&(v.diff()>0)&(v.diff().shift()<=0)]
    for (a,d),mask in zip(zip('ABC','DTU'),masks):
        e=block(p,mask.to_numpy())
        check(p,sig,a,z.values,dev.values,e)
        for field in ('signal','accept','reference','anchor','shock','scale'):
            assert np.allclose(sig[a+field][:-1],sig[d+field][1:],equal_nan=True)
        assert not sig[d+'signal'][0].any()
        assert np.isposinf(sig[d+'target']).all()
        assert (sig[d+'weight']==1).all() and (sig[a+'weight']==1).all()


def verify153(p,sig):
    z,s,fall=next(impulses(p))
    x=pd.DataFrame(p.close[:,:,45]).shift()
    band=x.rolling(50)
    d=(x-band.mean()).values
    w=band.std().values
    subset(p,sig,z,s,block(p,fall)&(w>0),[d>w,abs(d)<=w,d<-w])


def verify154(p,sig):
    v=np.log(pd.DataFrame(p.close[:,:,45]).div(p.market[:,45,3],axis=0))
    h=v.shift().rolling(50)
    dev=h.std()
    z=v-h.mean()
    ok=((dev>0)&v.notna()).rolling(6).sum()==6
    low=z<-2.5*dev
    recent=low.shift().rolling(5).sum()
    repeat=low.shift(fill_value=False)
    masks=[recent==0,repeat&~low.shift(2,fill_value=False),~repeat&(recent>0),low]
    for k,f in zip('ABCD',masks):
        check(p,sig,k,z.values,dev.values,block(p,(low&ok&f).values))
        assert not sig[k+'anchor'].any() and np.all(sig[k+'weight']==1)


def verify155(p,sig):
    from k12dev import NAMES
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    v=base.copy()
    for name in ['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']:
        ids=sorted(NAMES.index(g) for g in name.split())
        for i in np.flatnonzero(base[:,ids].sum(1)>1):
            order=sorted((z[i,j]/s[i,j],j) for j in ids if base[i,j])
            for _,j in order[1:]:
                v[i,j]=False
    n=base.sum(axis=1,keepdims=True)
    for k,w in zip('ABCD',[base&(n<3),base,v,base]):
        check(p,sig,k,z,s,base,w)
        assert not sig[k+'anchor'].any()
        assert np.all(sig[k+'weight']==(1/np.maximum(n[p.first:],1) if k=='B' else 1))


def verify156(p,sig):
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    tests=[np.zeros_like(base) for _ in 'ABC']
    for i,j in zip(*np.where(base)):
        seq=np.flatnonzero(~np.isfinite(p.close[i,j,25:45]))+25
        tests[0][i,j]=bool(len(seq)) and seq[-1]==44
        tests[1][i,j]=not (seq>=40).any()
        if tests[1][i,j] and (seq>=34).any():
            vol=(p.volume[i-40:i+1,j,40:46]*p.low[i-40:i+1,j,40:46]).sum(1)
            hist=pd.Series(vol[:-1]).dropna().tail(20)
            tests[2][i,j]=len(hist)==20 and vol[-1]>=hist.median()
    subset(p,sig,z,s,base,tests)


def verify157(p,sig):
    from rules65 import read
    from k12dev import NAMES
    z,s,fall=next(impulses(p))
    base=block(p,fall)
    p.hold=base
    p.calm=base.copy()
    rows=read()
    a,c=base.copy(),base.copy()
    listing=[rows[rows.ticker==name] for name in NAMES]
    for i,j in zip(*np.where(base)):
        t=p.calendar[i]
        df=listing[j]
        dates=df.record_date
        total=df.dps_rub[dates.between(t-pd.Timedelta(days=386),t-pd.Timedelta(days=344))].sum()
        a[i,j]=total==0
        c[i,j]=total<.02*p.close[i-1,j,45]
        p.calm[i,j]=not (dates.dt.to_period('M')==t.to_period('M')-12).any()
    for k,w in zip('ABCD',[a,base,c,base]):
        check(p,sig,k,z,s,base,w)
        assert np.all(sig[k+'weight']==1)


def verify158(p,sig):
    z,s,fall=next(impulses(p))
    x=pd.DataFrame(p.close[:,:,45]).shift()
    band=x.rolling(50)
    e=block(p,fall)&((x>band.mean()+band.std())&(band.std()>0)).values
    a,b,c=e.copy(),np.ones_like(z),e.copy()
    for i,t in enumerate(p.calendar):
        d=t.dayofweek
        if d>=4:
            a[i]=False
        if d==4:
            b[i]/=3
        if d<=4 and (t+pd.offsets.BDay(1)).month!=t.month:
            c[i]=False
    for k,w in zip('ABCD',[a,e,c,e]):
        check(p,sig,k,z,s,e,w)
        assert not sig[k+'anchor'].any()
        assert np.all(sig[k+'weight']==(b[p.first:] if k=='B' else 1))
