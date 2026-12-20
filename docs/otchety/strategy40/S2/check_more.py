"""Independent signal reconstruction after the eighth triplet."""
from statistics import median
import numpy as np
from k12dev import NAMES
from check_signals import robust
from check_later import histturn


def own(p,first,end):
    x=np.log(p.close[:,:,end]/p.open[:,:,first])
    x[~np.isfinite(p.close[:,:,first:end+1]).all(2)]=np.nan
    s=robust(x)
    return x,s,(s>0)&(x < -2*s)


def verify82(p,sig):
    _,_,e=own(p,1,2)
    for k in 'ABCD':
        assert np.array_equal(e[p.first:],sig[k+'signal'])
        assert np.array_equal(sig[k+'weight']>0,sig[k+'accept'])
    sectors=['VTBR SBER','RTKM MTSS','TATN LKOH NVTK','OGKB HYDR IRAO']
    for d in np.flatnonzero(e[p.first:].any(1)):
        i=p.first+d
        l=[histturn(p,i,j,3) for j in range(len(NAMES))]
        js=[j for j in np.flatnonzero(e[i]) if l[j]]
        if not js:
            continue
        cutoff=median(z for z in l if z)
        tags={j:next((g for g in sectors if NAMES[j] in g.split()),NAMES[j]) for j in js}
        pool=sum(l[j]**.5 for j in js)
        for j in js:
            complete=np.isfinite(p.close[i-20:i,j,1:10]).all()
            sector=[h for h in js if tags[h]==tags[j]]
            tier=[l[h]>cutoff for h in sector]
            cnt=len(set(tags.values()))*len(set(tier))*tier.count(l[j]>cutoff)
            weights=(.5,.5*complete,min(1,len(js)/(2*cnt)),min(1,len(js)*l[j]**.5/(2*pool)))
            for k,w in zip('ABCD',weights):
                assert abs(sig[k+'weight'][d,j]-w)<1e-12


def verify83(p,sig):
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    x[~np.isfinite(p.market[:,1:3]).all((1,2))]=np.nan
    m=np.log(p.market[:,2,3]/p.market[:,1,0])
    y=x-m[:,None]
    s,t=robust(x),robust(y)
    ok=(s>0)&(t>0)
    f=ok&(x < -2*s)
    r=ok&(y < -2*t)
    both=f&r
    for k in 'ABCDTU':
        assert np.array_equal((r|f)[p.first:],sig[k+'signal'])
        assert np.array_equal(r[p.first:],sig[k+'anchor'])
        if k in 'AD':
            w=np.where(both,1,np.where(r|f,.5,0))
        else:
            w=dict(B=((m<0)[:,None]&r)|((m>=0)[:,None]&f),C=(f|r)&~both,T=f,U=r)[k]
        assert np.array_equal(w[p.first:],sig[k+'weight'])
        assert np.array_equal(w[p.first:]>0,sig[k+'accept'])


def verify84(p,sig):
    x,_,e=own(p,1,2)
    for k in 'ABCDN':
        assert np.array_equal(sig[k+'signal'],sig['Daccept'])
        assert not (sig[k+'accept']&~e[p.first:]).any()
    for d,j in zip(*np.nonzero(e[p.first:])):
        i=d+p.first
        rest=np.delete(x[i],j)
        m=np.isfinite(rest).sum()
        uv=[]
        for t in (1,2):
            h=p.low[i-40:i,j,t]*p.volume[i-40:i,j,t]
            h=h[np.isfinite(h)]
            if len(h)>=20:
                uv.append(p.volume[i,j,t]*p.low[i,j,t]/median(h[-20:]))
        ok=m>=12 and len(uv)==2
        assert sig['Daccept'][d,j]==ok
        if ok:
            a,b=uv
            falling=(rest<0).sum()
            tests=(3*falling>=2*m and a+b<2,3*falling<=m and b<1,a<1<=b,min(a,b)>=1)
            assert all(sig[k+'accept'][d,j]==t for k,t in zip('ABCN',tests))


def verify85(p,sig):
    x,s,e=own(p,1,3)
    for k in 'ABCD':
        assert np.array_equal(e[p.first:],sig[k+'signal'])
        assert not (sig[k+'accept']&~sig[k+'signal']).any()
    for d,j in zip(*np.nonzero(e[p.first:])):
        i=d+p.first
        path=np.r_[p.open[i,j,1],p.close[i,j,1:4]]
        a,b,c=np.log(path[1:]/path[:-1])
        tests=(2*(abs(a)+abs(b))<=s[i,j] and -c>s[i,j],
               all(x[i,j]<=2*z<0 for z in (a,b,c)),b<a<0 and 2*c>b,True)
        assert all(sig[k+'accept'][d,j]==flag for k,flag in zip('ABCD',tests))


def verify86(p,sig):
    x,_,e=own(p,1,3)
    v=p.market[:,1:4,3]
    wide=np.isfinite(x).sum(1)>=13
    good=wide&np.isfinite(v).all(1)
    m=np.log(v[:,2]/p.market[:,1,0])
    y=x-m[:,None]
    y[~good]=np.nan
    s=robust(y)
    last=np.full(len(v),np.nan)
    for k in range(3):
        last=np.where(np.isfinite(v[:,k]),v[:,k],last)
    z=x-np.log(last/p.market[:,1,0])[:,None]
    a,b,c=p.close[:,:,1:4].transpose(2,0,1)
    u=np.log(c/a)
    u[~np.isfinite(x)]=np.nan
    t=robust(u)
    short=(a>=p.open[:,:,1])&(t>0)&(u < -2*t)
    run=(c<b)&(b<a)&(x<0)&(short|((a<p.open[:,:,1])&e))
    checks=dict(A=(x<0)&(s>0)&(y < -2*s),B=run,C=e&~good[:,None],D=e,
                F=(x<0)&(s>0)&wide[:,None]&(z < -2*s))
    for k,w in checks.items():
        assert np.array_equal(w[p.first:],sig[k+'accept'])
        assert np.array_equal((e if k=='C' else w)[p.first:],sig[k+'signal'])


def verify87(p,sig):
    x,s,e=own(p,1,2)
    r=np.full_like(x,np.nan)
    for j in range(len(NAMES)):
        z=np.delete(x,j,axis=1)
        use=np.isfinite(z).sum(1)>=12
        r[use,j]=x[use,j]-np.nanmedian(z[use],axis=1)
    t=robust(r)
    ok=(s>0)&(t>0)&(x<0)&np.isfinite(r)
    for k in 'ABCD':
        assert np.array_equal(sig[k+'signal'],sig[k+'accept'])
        assert not (sig[k+'signal']&~ok[p.first:]).any()
    for d,j in zip(*np.nonzero(ok[p.first:])):
        i=d+p.first
        a=x[i-120:i,j]
        w=a[np.isfinite(a)][-60:]
        tests=(x[i,j]<median(w)-2*s[i,j],(w<=x[i,j]).sum()<3,r[i,j] < -2*t[i,j],e[i,j])
        assert all(sig[k+'signal'][d,j]==a for k,a in zip('ABCD',tests))


def verify88(p,sig):
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    x[~np.isfinite(p.market[:,1:3]).all((1,2))]=np.nan
    m=np.log(p.market[:,2,3]/p.market[:,1,0])
    beta=np.full_like(x,np.nan)
    for j in range(len(NAMES)):
        seq=[]
        for i in np.flatnonzero(np.isfinite(x[:,j])):
            t=seq[-60:]
            if len(t)==60 and i-t[0]<=120 and m[t]@m[t]>0:
                beta[i,j]=(x[t,j]@m[t])/(m[t]@m[t])
            seq.append(i)
    r=np.where(beta>0,x-beta*m[:,None],np.nan)
    s=robust(r)
    for d in range(len(p.days)):
        i=p.first+d
        z={j:r[i,j]/s[i,j] for j in range(len(NAMES)) if s[i,j]>0 and np.isfinite(r[i,j])}
        w=np.zeros((4,len(NAMES)))
        if len(z)>=13 and min(z.values()) < -1.5 and max(z.values())>0:
            a,b=min(z,key=z.get),max(z,key=z.get)
            w[3,a]=1
            w[2,[a,b]]=.5
            w[0,a]=len(z)<=3*sum(x[i,h]<0 for h in z)<=2*len(z)
            if z[b]>1.5:
                w[1,a]=1/(1+beta[i,a]/beta[i,b])
                w[1,b]=1-w[1,a]
        for k,v in zip('ABCD',w):
            assert np.array_equal(w[2]>0,sig[k+'signal'][d])
            assert np.array_equal(v>0,sig[k+'accept'][d])
            assert np.allclose(v,sig[k+'weight'][d])
            assert np.array_equal(r[i,v>0]>0,sig[k+'shock'][d,v>0]>0)


def verify89(p,sig):
    x=np.log(p.close[:,:,3]/p.close[:,:,1])
    x[~np.isfinite(p.close[:,:,2])]=np.nan
    x[~np.isfinite(p.market[:,1:4]).all((1,2))]=np.nan
    s=robust(x)
    u=np.log(p.close[:,:,1]/p.open[:,:,1])
    m=np.log(p.market[:,1,3]/p.market[:,1,0])
    phase=np.log(p.close[:,:,3]/p.close[:,:,2])
    amount=p.low[:,:,3]*p.volume[:,:,3]
    for d in range(len(p.days)):
        i=d+p.first
        z={j:x[i,j]/s[i,j] for j in range(len(NAMES)) if s[i,j]>0 and np.isfinite(x[i,j])}
        for a,b in zip('ABC','XYZ'):
            l,r=[],[]
            if z and min(z.values()) < -2:
                j=min(z,key=z.get)
                f,v,lim={'A':(u[i],np.log(s[i]),np.log(1.5)),
                         'B':(phase[i],np.log(amount[i]),np.log(2)),
                         'C':(u[i]-m[i],u[i],.003)}[a]
                possible=[t for t in z if -2<=z[t]<0 and np.sign(f[t])==np.sign(f[j])
                          and abs(v[t]-v[j])<=lim]
                if possible:
                    l,r=[j],[min(possible,key=lambda h:abs(v[h]-v[j]))]
            for k,ids in ((a,l),(b,r)):
                assert list(np.flatnonzero(sig[k+'signal'][d]))==sorted(l+r)
                assert list(np.flatnonzero(sig[k+'accept'][d]))==ids


def verify90(p,sig):
    x,s,e=own(p,1,2)
    y=p.calendar.year
    def fit(vals,n):
        a=vals[np.isfinite(vals)]
        if len(a)<n:
            return np.nan,np.nan
        m=median(a)
        return m,1.4826*median(abs(a-m))
    for k in 'ABCD':
        assert np.array_equal(sig[k+'signal'],sig[k+'accept'])
        assert not sig[k+'signal'][p.days.year<2017].any()
    for j in range(len(NAMES)):
        m0,b=fit(x[(y==2015)|(y==2016),j],250)
        for year in range(2017,2022):
            v=fit(x[y==year-1,j],120)[1]
            for i in np.flatnonzero(y==year):
                val=x[i,j]
                h=x[i-120:i,j]
                m,t=fit(h[np.isfinite(h)][-60:],60)
                gap=(p.calendar[i]-p.calendar[i-1]).days
                ok=val<0 and b>0 and v>0 and t>0
                tests=(val<m0-2*b,val<m0-2*v,val<m-2*t and gap<3,val<m-2*t)
                assert all(sig[k+'signal'][i-p.first,j]==(ok and z) for k,z in zip('ABCD',tests))


def verify91(p,sig):
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    x[~np.isfinite(p.market[:,1:3]).all((1,2))]=np.nan
    s=robust(x)
    e=((s>0)&(x < -2*s))[p.first:]
    for k in 'ABCD':
        for name in ('signal','accept'):
            assert np.array_equal(e,sig[k+name])
        assert np.allclose(p.close[p.first:,:,2][e]*.999,sig[k+'anchor'][e])


def verify92(p,sig):
    x,s,e=own(p,1,2)
    sector={NAMES.index(t):g for g in ['VTBR SBER','LKOH TATN NVTK','RTKM MTSS','HYDR IRAO OGKB']
            for t in g.split()}
    six={NAMES.index(t) for t in 'VTBR SBER MOEX LKOH NVTK TATN'.split()}
    history=[]
    for i in range(len(x)):
        src={}
        dst={}
        if np.isfinite(x[i]).all():
            mid=median(x[i])
            width=median(abs(x[i]-mid))*1.4826
            past=[w for d,w in history[-60:] if i-d<=120]
            history.append((i,width))
            if i>=p.first and (s[i]>0).all() and e[i].any():
                l=[histturn(p,i,j,3) for j in range(len(NAMES))]
                if all(l):
                    ids=list(range(len(NAMES)))
                    z=x[i]/s[i]
                    large=sorted(ids,key=lambda j:-l[j])[:8]
                    busy=[j for j in ids if p.volume[i,j,2]*p.low[i,j,2]>=(histturn(p,i,j,2) or np.inf)]
                    sectors=[j for j in sector if len(past)==60 and width<=median(past) and x[i,j]<mid]
                    for j in sorted(ids,key=lambda h:z[h]):
                        if z[j]<-2:
                            if j in six:
                                src.setdefault('X',j)
                            if j in large and j in busy:
                                src.setdefault('Y',j)
                            if j in sectors:
                                src.setdefault('Z',j)
                        elif z[j]<-1:
                            if j not in six and 'X' in src:
                                dst.setdefault('A',j)
                            if j not in large and j in busy and 'Y' in src:
                                dst.setdefault('B',j)
                            if j in sectors and 'Z' in src and sector[j]!=sector[src['Z']]:
                                dst.setdefault('C',j)
        if i>=p.first:
            for a,b in zip('ABC','XYZ'):
                for k,selected in ((a,dst),(b,src)):
                    assert list(np.flatnonzero(sig[k+'accept'][i-p.first]))==([selected[k]] if k in selected else [])
                    assert set(np.flatnonzero(sig[k+'signal'][i-p.first]))==({src.get(b),dst.get(a)}-{None})


def verify93(p,sig):
    _,_,event=own(p,1,2)
    for k in 'ABCD':
        for f in ('signal','accept'):
            assert np.array_equal(event[p.first:],sig[k+f])


def verify94(p,sig):
    x,_,e=own(p,1,2)
    spread=np.log(p.high[:,:,9]/p.low[:,:,9])
    simultaneous=e.sum(1)>=4
    for d in range(len(p.days)):
        i=d+p.first
        data={}
        for j in np.flatnonzero(e[i]):
            h=x[i-120:i,j]
            v=spread[i-40:i,j]
            t=e[i-120:i,j]
            if np.isfinite(v).sum()>=20:
                data[j]=(median(abs(h[np.isfinite(h)][-60:])),median(v[np.isfinite(v)][-20:]),
                         (1+simultaneous[i-120:i][t].sum())/(2+t.sum()),1)
        for col,k in enumerate('ABCD'):
            assert list(np.flatnonzero(sig[k+'signal'][d]))==list(data)
            assert np.array_equal(sig[k+'signal'][d],sig[k+'accept'][d])
            vals=[v[col] for v in data.values()]
            for j,a in data.items():
                rank=sum(z>a[col] for z in vals)+.5*(1+vals.count(a[col]))
                assert sig[k+'weight'][d,j]==rank/(len(data)+1)
            assert np.isclose(sig[k+'weight'][d].sum(),len(data)/2)


def verify95(p,sig):
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    x[~np.isfinite(p.market[:,1:3]).all((1,2))]=np.nan
    m=np.log(p.market[:,2,3]/p.market[:,1,0])[:,None]
    s,t=robust(x),robust(x-m)
    q=(s>0)&(t>0)
    for k,mask in zip('ABCXYZ',[(x-m < -2*t),(x < -2*s)&(x-m < -2*t),(x < -2*s)&(m>0)]*2):
        for field in ('signal','accept'):
            assert np.array_equal((q&mask)[p.first:],sig[k+field])
    rng=np.random.Generator(np.random.PCG64(9501))
    p.directions=[]
    shapes=(p.split,len(p.days)-p.split)
    for _ in range(20000):
        draw=[]
        for count in shapes:
            h=(count+20)//21
            z=[1]*((h+1)//2)+[-1]*(h//2)
            draw.extend(rng.permutation(z))
        p.directions.append(draw)
    p.directions=np.array(p.directions)
    p.blocks=np.r_[np.arange(p.split)//21,(p.split+20)//21+np.arange(shapes[1])//21]


def check95(p,key,books,reconciled,report):
    origin='ABC'['XYZ'.index(key)]
    a,b=books[origin],books[key]
    for field in a.dtype.names:
        if field not in ('gross','net'):
            assert np.array_equal(a[field],b[field])
    draws=p.directions[:,p.blocks[a['day']]]
    assert np.array_equal(b['gross'],a['gross']*draws[0])
    net,exp,mask=reconciled[origin]
    out=net.copy()
    out[b['day'],b['j']]+=b['gross']-a['gross']
    assert np.array_equal(out[b['day'],b['j']],b['net'])
    if 'orientation' in report:
        for i,k in enumerate([a['day']<p.split,a['day']>=p.split]):
            gross=a['gross'][k]
            pv=(1+np.count_nonzero(draws[:,k]@gross>=gross.sum()))/20001
            assert pv==report['orientation'][origin]['p'][i]
    return out,exp,mask


def verify96(p,sig):
    x,s,e=own(p,1,2)
    y=p.calendar.year
    def mad(a):
        return median(abs(a-median(a)))*1.4826
    events=np.zeros_like(e)
    for j in range(len(NAMES)):
        base=x[(y>=2015)&(y<=2016),j]
        a=base[np.isfinite(base)]
        if len(a)<250 or mad(a)<=0:
            continue
        fixed=min(0,median(a)-2*mad(a))
        for t in range(2017,2022):
            h=x[y==t-1,j]
            h=h[np.isfinite(h)]
            if len(h)>=120 and mad(h)>0:
                events[y==t,j]=(s[y==t,j]>0)&(x[y==t,j]<fixed)
    e=events[p.first:]
    for k in 'ABCD':
        assert np.array_equal(e,sig[k+'signal'])
        if k!='A':
            assert np.array_equal(e,sig[k+'accept'])
    for d in range(len(p.days)):
        i=p.first+d
        risk={}
        for j in np.flatnonzero(e[d]):
            hist=np.log(p.high[i-40:i,j,3]/p.low[i-40:i,j,3])
            hist=hist[np.isfinite(hist)][-20:]
            if len(hist)==20:
                risk[j]=median(hist)
            turn=min(histturn(p,i,j,h) or 0 for h in (3,9))
            assert sig['Cweight'][d,j]==(1 if turn*17>=100000000 else .25)
        assert list(np.flatnonzero(sig['Aaccept'][d]))==([min(risk,key=risk.get)] if risk else [])


def verify97(p,sig):
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    x[~np.isfinite(p.market[:,1:3]).all((1,2))]=np.nan
    m=np.log(p.market[:,2,3]/p.market[:,1,0])
    y=p.calendar.year
    def threshold(v):
        a=v[(y>=2015)&(y<=2016)&np.isfinite(v)]
        if len(a)<250:
            return np.nan
        center=median(a)
        s=median(abs(a-center))*1.4826
        return min(0,center-2*s) if s>0 else np.nan
    tests={k:np.zeros_like(x,bool) for k in 'ABCDT'}
    for j in range(len(NAMES)):
        a,b=threshold(x[:,j]),threshold(x[:,j]-m)
        if not np.isfinite(a+b):
            continue
        d=(x[:,j]<a)&(y>=2017)
        t=(x[:,j]-m<b)&(y>=2017)
        for i in np.flatnonzero(d|t):
            ratios=[]
            for k in (1,2):
                v=p.volume[i-40:i+1,j,k]*p.low[i-40:i+1,j,k]
                hist=v[:-1][np.isfinite(v[:-1])]
                if len(hist)>=20:
                    ratios.append(v[-1]/median(hist[-20:]))
            if len(ratios)==2:
                tests['D'][i,j],tests['T'][i,j]=d[i],t[i]
                if ratios[0]<1<=ratios[1]:
                    tests['A'][i,j],tests['B'][i,j]=d[i],t[i]
                    tests['C'][i,j]=t[i] if m[i]<0 else d[i]
    for k,w in tests.items():
        for name in ('signal','accept'):
            assert np.array_equal(w[p.first:],sig[k+name])
