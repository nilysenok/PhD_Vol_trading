"""Second implementation of event filters for later rounds."""
import numpy as np
import pandas as pd


def verify59(p, sig):
    c = lambda k: pd.DataFrame(p.close[:, :, k])
    sources = (c(53).shift(), c(0), c(46).shift(), pd.DataFrame(p.open[:, :, 1]))
    end = (c(1), c(2), c(52).shift(), c(2))
    common = np.ones_like(p.open[:, :, 1], dtype=bool)
    signals = {}
    for name, a, b in zip('ABCD', sources, end):
        x = np.log(b/a)
        scale = np.full(x.shape, np.nan)
        for j in x:
            raw = x[j].dropna()
            rows = raw.index.to_numpy()
            if len(rows) < 60:
                continue
            win = np.lib.stride_tricks.sliding_window_view(raw.to_numpy(), 60)
            mad = np.median(abs(win - np.median(win, axis=1, keepdims=True)), axis=1)
            latest = np.searchsorted(rows, x.index, side='left') - 1
            ok = (latest >= 59) & (rows[np.maximum(latest-59,0)] >= x.index-120)
            scale[ok, j] = mad[latest[ok]-59]*1.4826
        common &= np.isfinite(x.to_numpy()) & (scale > 0)
        signals[name] = x.to_numpy() < -2*scale
        q = np.sqrt(a*b)
        assert np.allclose(q.to_numpy()[p.first:], sig[name+'target'], equal_nan=True)
        allowed = (c(2) < q)
        if name == 'C':
            allowed &= c(0) < q
        assert np.array_equal(allowed.to_numpy()[p.first:], sig[name+'accept'])
    for k in signals:
        assert np.array_equal((signals[k] & common)[p.first:], sig[k+'signal'])


def verify60(p, sig):
    from statistics import median
    for j in range(p.close.shape[1]):
        records = []
        for i in range(len(p.close)):
            a, b = p.close[i, j, 0], p.close[i, j, 2]
            x = np.log(b/a)
            if i >= p.first:
                window = [y for t,y in records[-60:] if t >= i-120]
                event = False
                if len(window) == 60:
                    mid = median(window)
                    dev = median([abs(y-mid) for y in window])
                    event = dev > 0 and x < -2 * 1.4826 * dev
                for name in 'ABCD':
                    assert sig[name+'signal'][i-p.first, j] == event
                    assert sig[name+'accept'][i-p.first, j] == event
                    assert np.isposinf(sig[name+'target'][i-p.first, j])
            if np.isfinite(x):
                records.append((i,x))


def verify_split(p, sig, b, cfg, ceiling, spec, parts, oracle, name='C'):
    entry, end, mode, budget = spec
    assert budget == 'split' and mode == 'target'
    records = [oracle(p, sig, name, leg, cfg, ceiling//2, (entry+i, end, mode, 'past'))
               for i,leg in enumerate(parts)]
    cash, exp = [records[0][i]+records[1][i] for i in range(2)]
    mask = records[0][2] | records[1][2]
    first, second = parts
    assert np.array_equal(b['q'], first['q']+second['q'])
    assert np.array_equal(cash[b['day'], b['j']], b['net'])
    assert np.array_equal(b['fee'],first['fee']+second['fee'])
    assert np.array_equal(b['debit'],first['debit']+second['debit'])
    assert np.array_equal(b['over_in'],first['over_in']|second['over_in'])
    hit = b['q'] > 0
    raw = p.volume[b['day'][hit]+p.first, b['j'][hit], b['sell'][hit]]
    assert np.array_equal(b['over_out'][hit],b['q'][hit]*100 > raw*cfg.participation)
    return cash, exp, mask


def verify61(p, sig):
    from statistics import median
    open4, close4, close5, close6 = p.open[:,:,4], p.close[:,:,4], p.close[:,:,5], p.close[:,:,6]
    raw = np.log(close4 / open4)
    for j in range(raw.shape[1]):
        for i in range(p.first, len(raw)):
            d = i - p.first
            prior = raw[i-120:i,j]
            last60 = prior[np.isfinite(prior)][-60:].tolist()
            passed = [False]*4
            if len(last60) == 60 and np.isfinite(p.close[i,j,1:7]).all():
                center = median(last60)
                scale = 1.4826 * median([abs(y-center) for y in last60])
                x = raw[i,j]
                assert np.isclose(sig['Dscale'][d,j],scale)
                end = close6[i,j]
                if scale > 0 and x < -2*scale and end < np.sqrt(close4[i,j]*open4[i,j]):
                    pool = [k for k in range(raw.shape[1]) if k != j
                            and np.isfinite(p.close[i,k,4:7]).all()]
                    if len(pool) >= 12:
                        m = median([raw[i,k] for k in pool])
                        n = median([np.log(close6[i,k]/close4[i,k]) for k in pool])
                        lo = min(p.low[i,j,1:4])
                        mid = close5[i,j]
                        passed = [mid/close4[i,j] < end/mid <= 1,
                                  close4[i,j] < lo <= end <= max(p.high[i,j,1:4]),
                                  x-m < -2*scale and abs(n) <= scale/4 and
                                  np.log(end/open4[i,j])-m-n < (x-m)/2, True]
            for k, test in zip('ABCD',passed):
                assert sig[k+'signal'][d,j] == passed[3] and sig[k+'accept'][d,j] == test


def subset(books):
    for key in 'ABC':
        b = books[key]
        active = b['q'] > 0
        assert np.array_equal(b[active], books['D'][active])


def verify62(p, sig):
    from statistics import median
    for name,ctrl,start,end in [('A','X',780,790), ('B','Y',600,620), ('C','Z',1020,1030)]:
        k,t = (start-590)//10, (end-590)//10
        x = np.log(p.close[:,:,t-1]/p.open[:,:,k])
        for j in range(x.shape[1]):
            for d in range(len(p.days)):
                i=d+p.first
                v=x[i-120:i,j]
                y=v[np.isfinite(v)][-60:].tolist()
                event=False
                if len(y)==60 and np.isfinite(p.close[i,j,k:t]).all():
                    m=median(y)
                    dev=median([abs(z-m) for z in y])
                    event=dev > 0 and x[i,j] < -2*1.4826*dev
                for a in (name,ctrl):
                    assert sig[a+'signal'][d,j]==sig[a+'accept'][d,j]==event


def verify_random(p, key, b, all_books, base):
    origin = dict(zip('XYZ','ABC'))[key]
    actual = all_books[origin]
    draws = np.random.Generator(np.random.PCG64(6201)).choice([-1,1],size=len(p.days))
    for f in b.dtype.names:
        if f not in ('gross','net'):
            assert np.array_equal(b[f],actual[f])
    gross = actual['gross']*draws[b['day']]
    assert np.array_equal(gross,b['gross'])
    net,exp,mask=base[origin]
    money=net.copy()
    money[b['day'],b['j']] += gross - actual['gross']
    assert np.array_equal(money[b['day'],b['j']],b['net'])
    return money,exp,mask


def robust(raw):
    """Return causal MAD via a dense valid-index table."""
    scale = np.full(raw.shape,np.nan)
    for j in range(raw.shape[1]):
        t = np.flatnonzero(np.isfinite(raw[:,j]))
        if len(t)<60:
            continue
        indexes = np.searchsorted(t,np.arange(len(raw)))[:,None]-np.arange(60,0,-1)
        keep = (indexes[:,0]>=0) & (t[indexes[:,0].clip(min=0)] >= np.arange(len(raw))-120)
        windows = raw[t[indexes[keep]],j]
        center = np.median(windows,axis=1,keepdims=True)
        scale[keep,j]=np.median(abs(windows-center),axis=1)*1.4826
    return scale


def verify63(p,sig):
    eod, auction = p.eod[:-1], p.close[:-1,:,53]
    c = p.close[1:,:,1]
    lo = p.low[:-1,:,1:-1]
    hi = p.high[:-1,:,1:-1]
    z = p.close[:-1,:,1:-1]
    vol = p.volume[:-1,:,1:-1]
    avg = sum(np.nansum(v*vol,axis=2) for v in (lo,hi,z))/np.nansum(vol,axis=2).clip(min=1)/3
    avg[np.isnan(vol).sum(axis=2)>4] = np.nan
    tail = np.sort(z[:,:,-6:],axis=2)
    med = (tail[:,:,2]+tail[:,:,3])/2
    med[np.isnan(tail[:,:,5])] = np.nan
    start=p.first-1
    common = np.isfinite(c)
    events = {}
    for name,r in zip('ABCD',(auction,med,avg,eod)):
        x=np.log(c/r)
        s=robust(x)
        assert np.allclose(sig[name+'reference'],r[start:],equal_nan=True)
        common &= np.isfinite(r) & (s>0)
        events[name]=(x < -2*s)
    for name,event in events.items():
        signal = common & event
        accept = signal if name!='A' else signal & (auction>z[:,:,-1]) & (c<z[:,:,-1])
        assert np.array_equal(sig[name+'signal'], signal[start:])
        assert np.array_equal(sig[name+'accept'], accept[start:])


def verify64(p,sig):
    def med(x):
        result = np.full(x.shape,np.nan)
        for j in range(x.shape[1]):
            s = pd.Series(x[:,j]).dropna()
            midpoint = s.rolling(20).median()
            last = pd.Series(s.index,index=s.index).shift(19)
            rows = np.arange(len(x))-1
            prev = last.reindex(rows,method='ffill').to_numpy()
            valid = prev >= rows+1-40
            result[valid,j] = midpoint.reindex(rows,method='ffill').to_numpy()[valid]
        return result

    start=p.first
    c1,c2,c3=[p.close[:,:,i] for i in range(1,4)]
    raw=np.where(np.isfinite(c1+c2),np.log(c3/p.open[:,:,1]),np.nan)
    s=robust(raw)
    w=np.log(np.maximum.reduce([p.high[:,:,i] for i in range(1,4)])/
             np.minimum.reduce([p.low[:,:,i] for i in range(1,4)]))
    mid=med(w)
    z1,z2,z3=[u/med(u) for u in [p.volume[:,:,i]*p.low[:,:,i] for i in (1,2,3)]]
    total=z1+z2+z3
    d=(s>0) & (raw < -2*s) & np.isfinite(total+mid)
    for k,cond in zip('ABCD',(total>=6,(total<3)&(w>mid),
                              (z1>z2)&(z2>z3)&(c1>c2)&(c2>c3),d)):
        assert np.array_equal(d[start:],sig[k+'signal'])
        assert np.array_equal((d&cond)[start:],sig[k+'accept'])


def verify65(p,sig):
    from rules65 import read
    from k12dev import NAMES
    info=read()
    forecast=np.zeros_like(p.open[:,:,1])
    for j,key in enumerate(NAMES):
        r=info[info.ticker==key].sort_values('record_date')
        days=r.record_date.to_numpy().astype('datetime64[D]').astype(int)
        sums=np.r_[0,r.dps_rub.cumsum().to_numpy()]
        now=p.calendar.values.astype('datetime64[D]').astype(int)
        forecast[:,j]=sums[np.searchsorted(days,now-343)]-sums[np.searchsorted(days,now-386)]
    assert np.allclose(forecast[p.first:],sig['expected'],atol=1.e-10)
    g=p.close[:-1,:,53]
    c,z=p.close[1:,:,1],p.close[1:,:,2]
    x=np.log(c/g)
    s=robust(x)
    f=forecast[1:]
    event=(s>0)&(x < -2*s)&np.isfinite(z)&(g>f)
    d=event & (z*z<g*c)
    a=d & (f==0)
    b=d & (c < (g-f)*np.exp(-2*s)) & (z*z < (g-f)*c)
    confirm=b&((f==0)|(z>c))
    for k,mask in zip('ABCD',(a,b,confirm,d)):
        assert np.array_equal(event[p.first-1:],sig[k+'signal'])
        assert np.array_equal(mask[p.first-1:],sig[k+'accept'])


def verify66(p,sig):
    ref=p.open[:,:,1]
    x=np.log(p.close[:,:,2]/ref)
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    s=robust(x)[p.first:]
    x=x[p.first:]
    buy=(x < -2*s)&(s>0)
    sell=(x > 2*s)&(s>0)
    for k,mask in zip('UABCZ',(buy,buy,sell,buy|sell,buy&sell)):
        assert np.array_equal(mask,sig[k+'signal']) and np.array_equal(mask,sig[k+'accept'])
        w=np.ones(mask.shape)
        for day in range(len(mask)):
            if k in 'AC' and buy[day].sum()>=5:
                w[day,buy[day]]=4.25/buy[day].sum()
            if k=='C' and sell[day].sum()>=5:
                w[day,sell[day]]=4.25/sell[day].sum()
        assert np.array_equal(w[mask],sig[k+'weight'][mask])


def sides(books,sig,p,cfg):
    for k,b in books.items():
        filled=b[b['q']>0]
        expected=-np.sign(sig[k+'shock'][filled['day'],filled['j']])
        assert np.array_equal(filled['side'],expected)
        if k in 'AC':
            for side in (-1,1):
                f = filled[filled['side']==side]
                cnt=np.bincount(f['day'],weights=f['debit'])
                assert (cnt<=cfg.capital*25).all()
    longs=books['C'][books['C']['side']==1]
    assert np.array_equal(longs,books['A'][books['A']['q']>0])


def residuals(p, sig, scores, eligible, extra=None):
    cut=p.first
    scales={k:robust(v)[cut:] for k,v in scores.items()}
    use=eligible[cut:] & np.logical_and.reduce([v>0 for v in scales.values()])
    for k,z in scores.items():
        assert np.allclose(z[cut:],sig[k+'shock'],equal_nan=True,atol=1.e-12)
        event=use & (z[cut:] < -2*scales[k])
        accept=event if not extra or k not in extra else event & extra[k][cut:]
        assert np.array_equal(event,sig[k+'signal']) and np.array_equal(accept,sig[k+'accept'])


def verify67(p,sig):
    from statistics import median
    own=np.log(p.close[:,:,3]/p.open[:,:,2])
    first=np.log(p.close[:,:,2]/p.open[:,:,1])
    ix=np.log(p.market[:,3,3]/p.market[:,2,0])
    lag=np.log(p.market[:,2,3]/p.market[:,1,0])
    scores={k:np.full_like(own,np.nan) for k in 'ABCDS'}
    for d in range(len(own)):
        if not np.isfinite(p.market[d,1:4]).all():
            continue
        good=np.isfinite(p.close[d,:,1:4]).all(1)
        if good.sum()<13:
            continue
        for j in np.flatnonzero(good):
            pool=[i for i in np.flatnonzero(good) if i!=j]
            y,x=median(first[d,pool]),median(own[d,pool])
            for k,sub in zip('ABCDS',(ix[d],y,lag[d],0,x)):
                scores[k][d,j]=own[d,j]-sub
    residuals(p,sig,scores,own<0)


def common_orders(books):
    for name in 'ABC':
        rows={}
        for k in (name,'D'):
            rows[k]={(b['day'],b['j']):b for b in books[k] if b['q']>0}
        for key in rows[name].keys() & rows['D'].keys():
            assert rows[name][key]==rows['D'][key]


def verify68(p,sig):
    from k12dev import NAMES
    sectors=('SBER VTBR','HYDR IRAO OGKB','TATN LKOH NVTK','RTKM MTSS')
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    vals={k:np.full_like(x,np.nan) for k in 'ABCD'}
    consent=np.zeros_like(x,dtype=bool)
    for sector in sectors:
        names=sector.split()
        for name in names:
            j=NAMES.index(name)
            stocks=pd.DataFrame(x).drop(columns=[j])
            market=stocks.median(1).where(stocks.count(axis=1)>=12).to_numpy()
            peers=x[:,[NAMES.index(k) for k in names if k!=name]].mean(1)
            days=np.flatnonzero(np.isfinite(x[:,j]+market+peers))
            for n,i in enumerate(days[60:],60):
                window=days[n-60:n]
                if i-window[0]>120:
                    continue
                m=market[window]
                sec=peers[window]
                if not np.any(m):
                    continue
                b=np.dot(m,sec)/np.dot(m,m)
                v=x[i,j]-market[i]
                vals['A'][i,j]=v-np.median(sec-m)
                vals['D'][i,j]=v
                vals['B'][i,j]=x[i,j]-peers[i]
                vals['C'][i,j]=v-peers[i]+b*market[i]
                consent[i,j]=market[i]*peers[i]>0
    residuals(p,sig,vals,x<0,{'B':consent})


def verify69(p,sig):
    from k12dev import NAMES
    y=p.close[:,:,2]
    ref=np.roll(p.close[:,:,53],1,axis=0)
    ref[0]=np.nan
    x=np.log(y/ref)
    s=robust(x)
    masked=np.where(np.isfinite(p.close[:,:,1:4]).all(2),x,np.nan)
    data=pd.DataFrame(masked,columns=NAMES)
    group=lambda a: data[a.split()].mean(axis=1,skipna=False).to_numpy()
    diff=group('SBER VTBR MOEX')-group('LKOH NVTK TATN')
    sd=robust(diff[:,None])[:,0]
    benchmark=np.isfinite(p.market[:,1:4,0]).all(1)
    pause=abs(np.log(p.market[:,3,3]/p.market[:,2,3]))
    for j,key in enumerate(NAMES):
        rest=data.drop(columns=key)
        cnt=rest.count(axis=1).to_numpy()
        neg=(rest<0).sum(axis=1).to_numpy()
        med=rest.median(axis=1).to_numpy()
        valid=benchmark & np.isfinite(masked[:,j]) & (cnt>=12)
        d=valid & (s[:,j]>0) & (x[:,j]<-2*s[:,j]) & (p.close[:,j,3]<np.sqrt(ref[:,j]*y[:,j]))
        b=d&(neg*3>=cnt*2)&(x[:,j]<med-s[:,j])&(4*pause<=s[:,j])
        mult=1 if key in ['SBER','MOEX','VTBR'] else -1 if key in ['TATN','NVTK','LKOH'] else 0
        c=valid & (abs(mult*diff)>2*sd) & (sd>0)
        for k,r in zip('ABCDL',(d&(neg*3<=cnt),b,c,d,c&(diff*mult<0))):
            assert np.array_equal(sig[k+'accept'][:,j],r[p.first:])
            assert np.array_equal(sig[k+'signal'][:,j],(c if k in 'CL' else d)[p.first:])


def match69(books,sig):
    for k in 'AB':
        mask=books[k]['q']>0
        assert np.array_equal(books[k][mask],books['D'][mask])
    c=books['C']
    assert np.array_equal(c[c['side']==1],books['L'][books['L']['q']>0])
    active=c[c['q']>0]
    assert np.array_equal(active['side'],-np.sign(sig['Cshock'][active['day'],active['j']]))


def verify70(p,sig):
    from statistics import median
    from bisect import bisect_left
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    m=np.log(p.market[:,2,3]/p.market[:,1,0])
    m[~np.isfinite(p.market[:,1:3,0]).all(1)]=np.nan
    scores={k:np.full_like(x,np.nan) for k in 'ABCD'}
    for j in range(x.shape[1]):
        seen=[]
        for i in np.flatnonzero(np.isfinite(m+x[:,j])):
            history=seen[-60:]
            seen.append(i)
            if len(history)<60 or history[0]<i-120:
                continue
            v=m[history]
            w=x[history,j]
            denom=np.dot(v,v)
            if denom<=0:
                continue
            rank=min(59,bisect_left(sorted(v),m[i]))
            match=sorted(history,key=lambda d:abs(m[i]-m[d]))[:7]
            for k,sub in zip('ABCD',(np.dot(v,w)/denom*m[i],sorted(w)[rank],median(x[match,j]),m[i])):
                scores[k][i,j]=x[i,j]-sub
    residuals(p,sig,scores,x<0)


def verify71(p,sig):
    ref=np.roll(p.close[:,:,53],1,axis=0)
    ref[0]=np.nan
    x=np.log(p.close[:,:,1]/ref)
    s=robust(x)
    first=p.market[:,1,3]/p.market[:,1,0]
    later=p.market[:,3,3]/p.market[:,1,3]
    later[~np.isfinite(p.market[:,1:4]).all((1,2))]=np.nan
    t=robust(np.log(later[:,None]))[:,0]
    end=p.close[:,:,3]
    d=(s>0)&(x < -2*s)&np.isfinite(p.close[:,:,1:4]).all(2)&(end<np.sqrt(p.close[:,:,1]*ref))
    d &= ((t>0)&np.isfinite(later))[:,None]
    a=d&(later[:,None]>=1)
    b=a&((first<1)&(later*later*first>=1))[:,None]
    c=d&(abs(np.log(later))<=t/2)[:,None]&(np.log(end/ref)-np.log(later)[:,None]<x/2)
    for k,events in zip('ABCD',(a,b,c,d)):
        assert np.array_equal(sig[k+'signal'],d[p.first:])
        assert np.array_equal(sig[k+'accept'],events[p.first:])
