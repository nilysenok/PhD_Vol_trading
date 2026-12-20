"""Reconstruct failed and filled bids from the original schedule and available prices."""
from fractions import Fraction
import numpy as np
from audit import integer,amount
from series05.verify_orders import turnover
from series07.verify_final import protected_fill
from series08.verify_horizon import earliest_net
from .verify_prices import prepare,standard,assignment,close_hit


def purchases(p,x,y,v,cfg):
    for h,valid in enumerate((x['day']<p.split,x['day']>=p.split)):
        a,b=x[valid],y[valid]
        m,n=a['q']>0,b['q']>0
        both=m&n
        change=(m!=n)|(both&((a['o']!=b['o'])|(a['buy']!=b['buy'])))
        def paid(r,q,market=False):
            cost=amount(r['o'],int(q),cfg.bp if market or r['route']=='market' else 0)
            return integer(cost)+integer(cost/2000)
        price=0
        for r,t in zip(a[both],b[both]):
            q=min(r['q'],t['q'])
            price+=paid(t,q)-paid(r,q)
            assert t['sell']==r['sell'] and t['x']==r['x']
        size=(a['net']-b['net'])[both].sum()-price
        limits=a[m&(a['route']=='limit')]
        penalty=sum(paid(r,r['q'],True)-paid(r,r['q']) for r in limits)
        repeats=a[m&(a['retry']>0)]
        result=np.array([change.sum(),both.sum(),price,size,(m&~n).sum(),a['net'][~n].sum(),
                         (n&~m).sum(),b['net'][~m].sum(),len(limits),penalty,len(repeats),repeats['net'].sum()])
        assert np.array_equal(result/[1,1,100,100,1,100,1,100,1,100,1,100],v['bid'][h])
    t=earliest_net(x,p.split)-earliest_net(y,p.split)
    assert v['cash']==[t/100,(x['net'].sum()-y['net'].sum()-t)/100]


def verify406(p,sig):
    clock=assignment(p,standard)
    def accept(k,m,*args):
        if k in 'BW':
            d,j=np.where(m)
            m[d,j]=np.isfinite(p.close[p.first+d,j,clock[p.first+d,j]])
        return m
    temp=dict(sig,Bentry=sig['Tentry'],Wentry=sig['Tentry'])
    entry=prepare(p,temp,dict.fromkeys('ABCTUWX',clock),
                  lambda p,k,i,j,b,t,cfg:clock[i,j]+6+cfg.delay,approved=accept)
    for k in 'BW':
        entry[k]+=sig[k+'signal']
        assert np.array_equal(entry[k],sig[k+'entry'])
    def ceiling(k,i,j,cfg,normal):
        if k not in 'ACUX':
            return normal
        h=int(clock[i,j])+cfg.delay
        return min(turnover(p,i,j,v,cfg) for v in (h,h+2+cfg.delay))
    def times(k,b,slots,cfg):
        actual=slots.copy()
        for row in b:
            d,j=int(row['day']),row['j']
            i=p.first+d
            h=int(clock[i,j])
            t=h+int(k in 'BW')+cfg.delay
            assert row['primary']==t and row['known_at']==54*d+t-cfg.delay and row['release']==d+1
            prev=sorted(p.close[i,j,h-9:h-3])
            mid=(prev[2]+prev[3])/2
            assert (row['floor'],row['center'],row['roof'])==(prev[0],mid,prev[-1])
            assert row['hit']==(close_hit(p,i,j,row['buy'],mid) if row['q'] else -1)
            retry=0
            expiry=False
            if k=='T' or row['status'] in ('no_budget','filter'):
                reason='' if row['q'] else row['status']
                assert not row['bid']
            else:
                level=min(p.low[i,j,h-3:h]) if k in 'BW' else p.close[i,j,h-1]
                assert row['bid']==level
                o=p.open[i,j,t]
                reason=('sub_lot' if not row['posted'] else 'no_open' if not np.isfinite(o)
                        else 'no_fill' if p.low[i,j,t]>=level else 'uncertain' if k in 'UWX' and o>=level else '')
                expiry=reason in ('no_fill','uncertain')
                if reason=='no_fill' and k in 'CX' and p.close[i,j,t+1]<prev[0]:
                    actual[d,j]=t+2
                    retry=t+2+cfg.delay
                elif reason:
                    assert row['status']==reason and not row['q']
            assert (row['reason'],row['retry'])==(reason,retry)
            assert (row['cancel_after'],row['cancelled'])==(t*expiry,(t+1)*expiry)
            if not retry:
                assert not row['reposted']
            if row['status'] in ('no_budget','filter'):
                assert not row['posted'] and not row['frozen']
        return actual
    def send(row,k,i,j,t,money,lot,cfg):
        assert integer(money)==row['frozen']==row['limit']
        if k=='T':
            return protected_fill(row,k,i,j,t,money,lot,cfg,p)
        level=Fraction(str(row['bid']))
        qty=money//(level*lot)*lot
        assert qty==row['posted']
        if row['retry']:
            cap=level*201/200
            q=money//(cap*lot*(10000+cfg.bp)/10000)*lot
            assert row['reposted']==q and t==row['retry'] and float(cap)==row['guard']
            o=p.open[i,j,t]
            err='sub_lot' if not q else 'no_open' if not np.isfinite(o) else 'guard' if Fraction(str(o))>cap else ''
            if err:
                assert row['status']==err
                return None
            assert row['route']=='market'
            return o,q
        assert row['guard']==0
        if row['reason']:
            return None
        assert row['route']=='limit'
        return float(level),qty
    def prove(b,v,cfg):
        for k,r in b.items():
            purchases(p,r,b['T'],v[k],cfg)
            assert v[k]['reasons']=={str(name):list(r['reason']).count(name) for name in set(r['reason'])}
        m=b['C']['retry']==0
        assert np.array_equal(b['A']['net'][m],b['C']['net'][m])
        assert not b['A']['q'][~m].any()
    p.verify_ceiling,p.retry_slots,p.submitted,p.prove_pairs=ceiling,times,send,prove
    return entry


def verify407(p,sig):
    from .verify_prices import usual
    from series07.verify_final import flow_check
    from statistics import median
    h=assignment(p,standard)
    entry=prepare(p,sig,dict(dict.fromkeys('ABCT',h),W=usual(p)),lambda p,k,i,j,b,t,cfg:b+6)
    old=p.prove_pairs
    def ceiling(k,i,j,cfg,normal):
        if k in 'TW':
            return normal
        t=int(h[i,j])
        if k=='B':
            x=p.high if cfg.upper else p.low
            limit=Fraction(str(median([x[i,j,a]*p.volume[i,j,a] for a in range(t-9,t-3)])))
        else:
            limit=turnover(p,i,j,t+cfg.delay+dict(A=3,C=6)[k],cfg)
        return min(normal,limit)
    def prove(b,v,cfg):
        old(b,v,cfg)
        y=b['T']
        for k in 'ABC':
            x=b[k]
            assert np.array_equal(x['day'],y['day']) and np.array_equal(x['j'],y['j'])
            assert np.all(x['q']<=y['q'])
            diff=np.zeros(2,int)
            for a,r in zip(x,y):
                if a['q']!=r['q']:
                    diff[int(a['day']>=p.split)]+=1
                if a['q']:
                    assert all(a[t]==r[t] for t in ('buy','sell','o','x'))
            assert np.array_equal(v[k]['changes'],diff) and v[k]['saved']==(y['debit'].sum()-x['debit'].sum())/100
            for key in 'TW':
                flow_check(p,x,b[key],v[k][key],cfg)
    p.verify_ceiling,p.prove_pairs=ceiling,prove
    return entry
