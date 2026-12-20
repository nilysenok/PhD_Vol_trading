"""One causal order following a move out of an earlier intraday range."""
from decimal import Decimal
import numpy as np
from book import Rule,price,charge,cents
from series04.longbook import block
from series04.rules180 import scale,normalized
from series07.orders import VARIABLE,submit,coverage

TIMES=range(10,44,3)
FIELDS=[('posted','i8'),('guard','f8'),('known_at','i4'),('release','i4'),
        ('floor','f8'),('center','f8'),('roof','f8'),('hit','i2')]


def window(p,h):
    history=p.close[:,:,h-9:h-3]
    bottom=history.min(2)
    top=history.max(2)
    mid=np.median(history,axis=2)
    before=p.open[:,:,h-3]
    close=p.close[:,:,h-1]
    full=p.present[:,:,h-9:h].all(2)
    return bottom,mid,top,before,close,full


def departure(p,h,window):
    low,mid,high,o,c,full=window
    return full&(low<=o)&(o<=high)&(c<low)&(mid-c>high-low)&(100*c<99*mid)


def regular(p):
    t,j=np.indices(p.close.shape[:2])
    w=t-p.first+7*j
    return np.where(w%24==0,10+3*((w//24)%12),0)


def choose(p,selectors):
    arms={k:np.zeros_like(p.present[:,:,0],int) for k in selectors}
    for h in TIMES:
        values=window(p,h)
        for k,fn in selectors.items():
            first=arms[k]
            first[(first==0)&fn(p,h,values)]=h
    return arms


def preparation(p,k,a,cfg,earlier):
    d,j=int(a['day']),a['j']
    i=p.first+d
    h=p.entries[k][i,j]
    a['known_at'],a['release']=d*54+h,d+1
    a['floor'],a['center'],a['roof']=[z[i,j] for z in p.band[k][:3]]
    a['hit']=-1
    p.current=a


def install(p,events,decide,slots=TIMES,all_days=False):
    p.extra_fields=FIELDS.copy()
    p.market_only,p.submit,p.prepare=True,submit,preparation
    p.entries,p.band={},{}
    out={}
    for k,times in events.items():
        use=block(p,times>0,1)
        if all_days:
            use=times>0
            use[:p.first]=False
            use[-1]=False
        p.entries[k]=np.where(use,times,2)
        low,mid,high,c=[np.full(use.shape,np.nan) for _ in range(4)]
        for h in slots:
            pick=use&(times==h)
            a=p.close[:,:,h-9:h-3][pick]
            low[pick],mid[pick],high[pick]=a.min(1),np.median(a,1),a.max(1)
            c[pick]=p.close[:,:,h-1][pick]
        p.band[k]=(low,mid,high,c)
        out[k]=Rule(mid,c-mid,high-low,use,use&np.isfinite(c),
                    np.full_like(mid,np.inf),np.full(use.shape,62),2,52,'multi')
    def early(p,k,i,j,o,q,cfg):
        a=p.current
        assert (a['day'],a['j'])==(i-p.first,j)
        bar=int(a['buy'])
        truth=p.close[i,j,bar:51]>=a['center']
        if truth.any():
            a['hit']=bar+int(truth.argmax())
        when=decide(p,k,i,j,bar,int(a['hit']),cfg)
        if when:
            assert bar<when+cfg.delay<=52
            p.quick=when
            return True
        return False
    p.early=early
    return out


def split(p,x,y):
    for k in ('day','j','buy','limit','posted','guard','o','q','debit','hit'):
        assert np.array_equal(x[k],y[k])
    changed=x['sell']!=y['sell']
    a=x['net']-y['net']
    assert not a[~changed].any()
    clean=~(x['over_in']|x['over_out']|y['over_out'])
    halves=x['day']<p.split,x['day']>=p.split
    return dict(changes=[(changed&m).sum() for m in halves],profit=[a[m].sum()/100 for m in halves],
                clean_n=[(changed&clean&m).sum() for m in halves],
                clean=[a[m&clean].sum()/100 for m in halves])


def path(p,x,cfg):
    z=np.zeros((2,7),np.int64)
    for r in x[x['q']>0]:
        d,j,b=int(r['day']),r['j'],int(r['hit'])
        part=z[int(d>=p.split)]
        part[5:]+=[r['early_miss'],r['sell']>r['due']]
        if b<0:
            part[3:5]+=[1,r['net']]
            continue
        q=int(r['q'])
        pay=sum(charge(q,price(r['o'],cfg.bp)))
        mark=cents(Decimal(str(p.close[p.first+d,j,b]))*q)
        assert b<r['sell']
        part[:3]+=[1,mark-pay,int(r['net'])-mark+pay]
    assert z[:,[1,2,4]].sum()==x['net'].sum()
    return z/[1,100,100,1,100,1,1]
