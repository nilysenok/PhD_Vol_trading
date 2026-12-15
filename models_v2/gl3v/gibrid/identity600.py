"""K603. Time transfer of the identity of a profile, separate from RV forecasting."""
import numpy as np
import pandas as pd

SIGNALS = 'PBJ'
N = 17
CUT = 1.e-10
IRAO = pd.Timestamp('2015-01-20')


def samples(panel,names,period):
    sub = panel[panel.date.between(period.start_time,period.end_time)]
    def wide(col):
        z = sub.pivot(index='date',columns='ticker',values=col).reindex(columns=names)
        return z.index,z.to_numpy(float)
    dates,y = wide('rv')
    _,j = wide('jump')
    valid = np.all(np.isfinite(y)&(y>0.)&np.isfinite(j)&(j>=0.),axis=1)&(dates!=IRAO)
    ids = np.flatnonzero(valid)
    log = np.log(y[ids])
    market = (log.sum(axis=1,keepdims=True)-log)/(N-1)
    gap = log-market
    k = np.flatnonzero(np.diff(ids)==1)
    ix = np.arange(len(ids))
    pairs = {'P':(gap[k],gap[k+1],k,k+1),
             'B':(log,market,ix,ix),'J':(j[ids],y[ids],ix,ix)}
    return dates[ids].to_numpy('datetime64[D]'),len(dates),pairs


def value(left,right,signal):
    # Rows (possibly with a leading replicate dimension) refer to whole dates or pairs.
    if left.shape[-2]<22:
        return np.full(left.shape[:-2]+(N,),np.nan)
    if signal=='J':
        num,den = left.sum(axis=-2),right.sum(axis=-2)
    else:
        def center(x):
            return x-x.mean(axis=-2,keepdims=True)
        a,b = center(left),center(right)
        num = (a*b).sum(axis=-2)
        den = np.sqrt((a*a).sum(axis=-2)*(b*b).sum(axis=-2))
        den = np.where((np.ptp(left,axis=-2)==0.)|(np.ptp(right,axis=-2)==0.),0.,den)
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0.)


def centred(a):
    return a-a.mean(axis=-1,keepdims=True)


def profile(data,signal,omit=None):
    a,b,u,v = data[2][signal]
    keep = (u!=omit)&(v!=omit) if omit is not None else np.ones(len(a),bool)
    return value(a[keep],b[keep],signal)


def predict(past):
    d = centred(past)
    if not np.isfinite(d).all():
        d = np.zeros(N)
    return np.vstack([np.zeros(N)]+[np.roll(d,-i) for i in range(N)])


def compare(c,d):
    own = np.mean((c-d)**2,axis=-1)
    zero = np.mean(c*c,axis=-1)
    fake = (N*(zero+np.mean(d*d,axis=-1))-own)/(N-1)
    return zero-own,fake-own


def assess(past,actual,actions):
    d,c = centred(past),centred(actual)
    errors = ((actions-c)**2).mean(axis=-1)
    by_name = 2*c*d-d**2
    if not np.isfinite([c,d]).all():
        return errors,by_name,np.nan,np.nan
    center,worst = errors[0]-errors[1],errors[2:].min()-errors[1]
    np.testing.assert_allclose([center,errors[2:].mean()-errors[1]],compare(c,d),atol=1.e-12)
    np.testing.assert_allclose(center,by_name.mean(),atol=1.e-12)
    return errors,by_name,center,worst


def deleted(past,future,signal):
    d,c = [centred(profile(g,signal)) for g in (past,future)]
    for side,source in [('past',past),('future',future)]:
        for i,day in enumerate(source[0]):
            v = centred(profile(source,signal,i))
            center,other = compare(c,v) if side=='past' else compare(v,d)
            yield dict(side=side,day=str(day),center=center,other=other)


def indices(n,rng):
    starts = rng.integers(0,n,size=(999,(n+21)//22))
    return ((starts[:,:,None]+np.arange(22))%n).reshape(999,-1)[:,:n]


def bootstrap(past,future,signal,yr):
    rng = np.random.default_rng(600000+yr*10+SIGNALS.index(signal))
    def replicate(data):
        left,right,_,_ = data[2][signal]
        if len(left)<22:
            return np.full((999,N),np.nan)
        ix = indices(len(left),rng)
        pieces = [value(left[j],right[j],signal) for j in np.array_split(ix,16)]
        return centred(np.concatenate(pieces))
    d = replicate(past)
    c = replicate(future)
    return compare(c,d)[0]
