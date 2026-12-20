"""Reconstruct choices and timestamps from completed prices only."""
import numpy as np
from series05.verify_loss import hits
from series05.verify import confirm


def check(p,sig,k,x,s,due):
    confirm(p,sig,k,x,s,due>0,deadline=np.where(due[p.first:]>0,due[p.first:],224))


def verify258(p,sig):
    x,s,e=hits(p)
    g=p.close[:,:,0]
    f=p.close[:,:,1]
    for k in 'ABCDT':
        due=e.astype(int)*224
        if k!='D':
            for i,j in zip(*np.where(e)):
                if not p.close[i,j,45]>=g[i,j]:
                    continue
                due[i,j]=62
                if k=='T':
                    continue
                ok=(f<g if k=='A' else f>=g) if k!='B' else None
                if ok is None or ok[i+2,j]:
                    due[i+2,j]=116
                elif ok[i+3,j]:
                    due[i+3,j]=62
        check(p,sig,k,x,s,due)
    return dict.fromkeys('ABCDT',2)


def verify259(p,sig):
    x,s,e=hits(p)
    entries={}
    for k in 'ABCDT':
        due=np.zeros_like(e,int)
        slot=np.full_like(due,2)
        for i,j in zip(*np.where(e)):
            g=p.close[i,j,0]
            cut=p.close[i,j,7 if k=='C' else 45]
            if k=='D' or (k=='C' and cut<g):
                due[i,j]=224
                if k=='C':
                    slot[i,j]=8
            elif k=='T' or (k=='B' and cut>=g):
                due[i+2,j]=116
            elif k in 'AC' and cut>=g:
                f=p.close[i+2:i+4,j,:2]
                if f[0,0]>f[0,1]:
                    due[i+2,j]=116
                elif f[1,0]>f[1,1]:
                    due[i+3,j]=62
        check(p,sig,k,x,s,due)
        entries[k]=slot[p.first:]
    return entries



def original_group(p,e):
    from fractions import Fraction
    from series02.verify import old_median
    a=np.zeros_like(e)
    first=p.low[:,:,1]*p.volume[:,:,1]
    first[first<=0]=np.nan
    auction=p.low[:,:,0]*p.volume[:,:,0]
    auction[auction<=0]=np.nan
    w=np.log(p.high[:,:,1]/p.low[:,:,1])
    v,m,r=map(old_median,(first,first/auction,w))
    for i,j in zip(*np.where(e)):
        f=p.close[i,:,1]
        o=p.open[i,:,1]
        peers=np.isfinite(f+o)
        peers[j]=False
        start,_,_,end=p.market[i,1]
        broad=peers.sum()>=12 and end>start and f[j]<o[j]
        good=np.isfinite(v[i,j]+m[i,j]+r[i,j]+first[i,j]+auction[i,j])
        lo,hi,close=[Fraction(str(y[i,j,1])) for y in (p.low,p.high,p.close)]
        traded=good and first[i,j]>v[i,j] and hi>lo and 4*close<=3*lo+hi
        a[i,j]=broad or traded
    return a


def verify260(p,sig):
    from series02.verify import old_median
    x,s,e=hits(p)
    group=original_group(p,e)
    v=p.low[:,:,1]*p.volume[:,:,1]
    v[v<=0]=np.nan
    median=old_median(v)
    for k in 'ABCDT':
        due=e.astype(int)*224
        if k!='T':
            for i,j in zip(*np.where(e)):
                if not p.close[i,j,45]>=p.close[i,j,0] or (k=='A' and group[i,j]):
                    continue
                due[i,j]=62
                if k=='B' and not group[i,j]:
                    continue
                for h in (2,3):
                    a=i+h
                    if not p.close[a,j,0]>p.close[a,j,1]:
                        continue
                    if k=='C':
                        z=v[[i,a],j]-median[[i,a],j]
                        if np.isnan(z).any() or np.sum(z>0)!=1:
                            continue
                    due[a,j]=54*(4-h)+8
                    break
        check(p,sig,k,x,s,due)
    return dict.fromkeys('ABCDT',2)


def verify_pause(p,sig,condition,allow):
    x,s,e=hits(p)
    for k in 'ABCDT':
        due=e.astype(int)*224
        if k!='T':
            for i,j in zip(*np.where(e)):
                if not condition(k,i,j):
                    continue
                due[i,j]=62
                eligible=[u for u in (i+2,i+3) if p.close[u,j,1]<p.close[u,j,0] and allow(k,i,j,u)]
                if eligible:
                    due[eligible[0],j]=116 if eligible[0]==i+2 else 62
        check(p,sig,k,x,s,due)
    return dict.fromkeys('ABCDT',2)


def verify261(p,sig):
    def exit_after(k,i,j):
        y=p.close[:,j,45]
        if k=='B':
            idx=p.market[:,45,3]
            return y[i]/idx[i]>=y[i-1]/idx[i-1]
        level=dict(A=y[i-1],C=y[i-2],D=p.close[i,j,0])[k]
        return y[i]>=level
    return verify_pause(p,sig,exit_after,lambda *args:True)


def verify262(p,sig):
    from fractions import Fraction
    x,s,e=hits(p)
    def weight(k,d,j,rows):
        r=d+p.first
        if e[r,j] or k not in 'ABC':
            return 1.
        t,=[u for u in (r-2,r-3) if e[u,j]]
        v=p.close[r,j,1]
        if k=='A':
            return float(v<p.close[t,j,1])
        z,=[a for a in rows if a['day']==t-p.first and a['j']==j]
        if z['q']==0:
            return 0.
        assert 54<=z['sell']<108 and t+1<r
        if k=='B':
            paid=Fraction(str(z['x']))*(10000-p.scenario.bp)/10000
            return float(Fraction(str(v))<paid)
        lows=[p.low[a,j,b] for a in range(t+1,r+1) for b in range(54)
              if (a,b)>=(t+1,z['sell']-54) and (a,b)<=(r,0) and p.present[a,j,b]]
        return float(bool(lows) and v<min(lows))
    p.check_weight=weight
    return verify_pause(p,sig,lambda k,i,j:p.close[i,j,45]>=p.close[i,j,0],lambda *args:True)


def verify263(p,sig):
    from series04.verify_path import sectors
    _,_,first=hits(p)
    rivals={j:[u for u in g if j!=u] for g in sectors() for j in g}
    def ok(k,i,j,r):
        if k=='D':
            return True
        if k=='A':
            o,_,_,c=p.market[r,1]
            return c>o and p.open[r,j,1]>p.close[r,j,1]
        if k=='B':
            changes=[c-o for u,(c,o) in enumerate(zip(p.close[r,:,1],p.open[r,:,1]))
                     if j!=u and np.isfinite(c+o)]
            return len(changes)>=12 and sum(v>0 for v in changes)>len(changes)/2
        return j in rivals and all(p.close[i,u,45]<=p.close[r,u,1] for u in rivals[j])

    def residual(k,b,report):
        if k=='T':
            return
        values=[[],[]]
        for v in b:
            r,j=int(v['day'])+p.first,int(v['j'])
            if first[r,j] or v['q']==0:
                continue
            o=int(v['buy'])
            d,t=divmod(int(v['sell']),54)
            rates=([p.open[r+d,u,t]/p.open[r,u,o] for u in rivals[j]] if k=='C' else
                   [p.market[r+d,t,0]/p.market[r,o,0]])
            change=sum(rates)/len(rates)-1
            if np.isfinite(change):
                values[int(r>=p.first+p.split)].append((v['net']-change*v['debit'])/100)
        assert list(map(len,values))==report['observed']
        assert np.allclose(list(map(sum,values)),report['residual'],rtol=0,atol=1.e-6)
    p.proof=residual
    return verify_pause(p,sig,lambda k,i,j:p.close[i,j,45]>=p.close[i,j,0],ok)


def verify264(p,sig):
    from series02.verify import old_median
    v=p.low[:,:,1]*p.volume[:,:,1]
    v[v<=0]=np.nan
    w=sum(p.low[:,:,t]*p.volume[:,:,t] for t in range(9,46))
    w[w<=0]=np.nan
    prev,high=old_median(v),old_median(w)
    def ok(k,i,j,r):
        if k=='A':
            return v[r,j]>prev[r,j] and v[r,j]*prev[i,j]>v[i,j]*prev[r,j]
        if k=='B':
            def move(t):
                return np.log(p.close[t,j,0])-np.log(p.close[t,j,1])
            return move(i)*v[r,j]>move(r)*v[i,j]
        return k=='D' or w[r-1,j]>=high[r-1,j]
    return verify_pause(p,sig,lambda k,i,j:p.close[i,j,45]>=p.close[i,j,0],ok)


def verify265(p,sig):
    from fractions import Fraction
    from audit import amount,integer
    _,_,e=hits(p)

    def pay(r,k,i,j,t,money,step,cfg):
        if not e[i,j]:
            if r['bound_q']==0 and r['bound_cash']==0:
                assert r['status']=='filter'
                return None
            if k in 'AB':
                money=min(money,Fraction(20*max(0,int(r['bound_cash'])-2),2001))
        o=p.open[i,j,t]
        if not np.isfinite(o):
            assert r['status']=='no_open'
            return None
        lots=money//amount(o,step,cfg.bp)
        if k=='C' and not e[i,j]:
            lots=min(lots,int(r['bound_q'])//step)
        return o,step*lots

    def prove(k,b,report):
        cfg=p.scenario
        latest={}
        for r in b:
            d,j=int(r['day']),int(r['j'])
            cash=q=0
            if e[p.first+d,j]:
                latest[j]=r
            elif k!='D':
                before=latest[j]
                assert d-int(before['day']) in (2,3)
                prev=int(before['q'])
                if prev:
                    assert int(before['sell'])<54*(d-before['day'])
                    if k=='C':
                        q=prev
                    else:
                        value=amount(before['o' if k=='A' else 'x'],prev,cfg.bp if k=='A' else -cfg.bp)
                        cash=integer(value)+(1 if k=='A' else -1)*integer(value/2000)
            assert (q,cash)==(r['bound_q'],r['bound_cash'])
            if r['q']:
                assert r['route']=='market'
                if cash:
                    bill=amount(r['o'],int(r['q']),cfg.bp)
                    assert integer(bill)+integer(bill/2000)<=cash
    p.proof,p.submitted=prove,pay
    verify_pause(p,sig,lambda k,i,j:p.close[i,j,45]>=p.close[i,j,0],lambda *args:True)
    return dict.fromkeys('ABCDT',np.full(e[p.first:].shape,2))


def verify266(p,sig):
    x,s,e=hits(p)
    due=e.astype(int)*224
    for i,j in zip(*np.where(e)):
        if p.close[i,j,45]>=p.close[i,j,0]:
            due[i,j]=62
            for t in (i+2,i+3):
                if p.close[t,j,0]>p.close[t,j,1]:
                    due[t,j]=116 if t-i==2 else 62
                    break
    entries={}
    for k in 'ABCDTU':
        z=due if k!='T' else 224*e
        accept=z>0
        slots=np.full(e.shape,2)
        for i,j in zip(*np.where(accept&~e)):
            y=p.close[i,j]
            ok=None
            if k=='A':
                if y[0]>y[3]:
                    ok=4
            elif k=='B':
                for a in range(2,8):
                    if np.isfinite(y[1:a+1]).all() and y[a]>y[a-1] and not any(y[1:a]<y[a-1]):
                        ok=a+1
                        break
            elif k=='C':
                for a in range(2,8):
                    if y[a]*p.market[i,1,0]>=y[0]*p.market[i,a,3]:
                        ok=a+1
                        break
            else:
                ok=8 if k=='U' else 2
            if ok is None:
                accept[i,j]=False
            else:
                slots[i,j]=ok
        entries[k]=slots[p.first:]
        confirm(p,sig,k,x,s,z>0,accept,np.where(z[p.first:]>0,z[p.first:],224))
    return entries
