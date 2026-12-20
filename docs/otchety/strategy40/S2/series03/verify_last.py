"""Last four funding and execution tests."""
import numpy as np
from .verify import check,validate
from .verify_orders import recovery


def verify174(p,sig):
    z,s,e,_=recovery(p)
    p.hold=e
    ok=np.zeros_like(e)
    for i,j in zip(*np.where(e)):
        d=i-p.first
        g=(p.days[d+1]-p.days[d]).days
        r=p.rf[d]*g/((p.days[d]-p.days[d-1]).days if d else 1)
        w=[]
        for k in (8,46):
            a=[p.low[t,j,k]*p.volume[t,j,k] for t in range(i-40,i) if p.present[t,j,k] and p.present[t,j,53]]
            w.append(np.median(a[-20:]) if len(a)>=20 else 0)
        ok[i,j]=min(w)*17>=1e8*(1+.0014+r)
        assert sig['Bweight'][d,j]==1/g
    for k in 'ABCD':
        check(p,sig,k,z,s,e,ok if k=='C' else e)
        if k!='B':
            assert np.all(sig[k+'weight']==(.5 if k=='A' else 1))


def verify175(p,sig):
    z,s,e,_=recovery(p)
    p.hold=e
    for k in 'ABCDTU':
        check(p,sig,k,z,s,e)
    for i,j in zip(*np.where(e)):
        def turn(t,h):
            return p.low[t,j,h]*p.volume[t,j,h]
        v=[turn(t,1) for t in range(i-39,i+1) if p.present[t,j,53] and p.present[t,j,1]]
        liquid=len(v)>=20 and turn(i+1,1)*2>=np.median(v[-20:])
        d=i-p.first
        assert sig['Banchor'][d,j]==(8 if liquid else 2) and sig['Uanchor'][d,j]==10
        assert sig['Aanchor'][d,j]==p.close[i,j,45]
        count=lambda h,a:sum(not(turn(t,h)*17>=1.e8) for t in range(a-20,a))
        half=min(count(46,i-1),count(8,i))>=5
        for k in 'ABCDTU':
            assert sig[k+'weight'][d,j]==(.5 if k=='C' and half else 1.)


def verify176(p,sig):
    z,s,e,_=recovery(p)
    p.hold=e
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)


def legs176(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    answers=[]
    assert len(legs)==1+int(key=='B')
    for num,v in enumerate(legs):
        h=dict(sig)
        use=sig[key+'signal'].copy()
        w=np.ones_like(use,float)
        if key in 'AC':
            k=46+cfg.delay
            price=p.high if cfg.upper else p.low
            for d,j in zip(*np.where(use)):
                def limit(i):
                    a=[price[t,j,k]*p.volume[t,j,k] for t in range(i-40,i) if p.present[t,j,53] and p.present[t,j,k]]
                    return np.median(a[-20:]) if len(a)>=20 else np.nan
                value=limit(d+p.first)
                if key=='A':
                    use[d,j]=value*cfg.participation>=cfg.reserve
                else:
                    previous=limit(d+p.first-1)
                    w[d,j]=min(previous/value,1.) if np.isfinite(previous+value) else 0
        h[key+'accept']=use
        h[key+'weight']=w/2 if key=='B' else w
        spec=(46+num,49,'hold','common_two' if key=='B' else 'past')
        answers.append(oracle(p,h,key,v,cfg,funds-2 if key=='B' else funds,spec))
    return audit_sum(p,b,cfg,legs,answers)


def verify177(p,sig):
    from .verify import block
    from .verify_orders import up
    from series02.verify import gaps
    x,s,n=up(p)
    _,_,h,_=recovery(p)
    a=block(p,n|h)
    raw=gaps(p)
    g=np.zeros_like(n)
    g[p.first:]=raw&(p.close[p.first:,:,1]<p.close[p.first:,:,0])
    for k,test in zip('ABCDT',[a,a&~g,a&~g,g,n]):
        check(p,sig,k,x,s,n|h|g,test)
        assert np.all(sig[k+'weight']==1)
        if k!='D':
            for i,j in zip(*np.where(test)):
                d=i-p.first
                due=8 if p.close[i+1,j,1]<p.close[i+1,j,0] else 2
                if k!='T' and h[i,j]:
                    due=8
                if k=='C' and raw[d+1,j]:
                    due=1
                assert sig[k+'anchor'][d,j]==due
        else:
            assert not sig[k+'anchor'].any()


def legs177(p,sig,key,b,cfg,funds,legs,oracle):
    from series02.legs import audit_sum
    answers=[]
    if key!='D':
        answers.append(oracle(p,sig,key,legs[0],cfg,funds,(46,49,'morning','past')))
    if key not in 'AT':
        available=funds.copy()
        h=dict(sig)
        use=sig['Daccept'].copy()
        if key!='D':
            for t in legs[0]:
                i,j=t['day']+1,t['j']
                if not sig[key+'accept'][i-1,j]:
                    continue
                if key=='C' and t['q'] and t['sell']==55+cfg.delay:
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
