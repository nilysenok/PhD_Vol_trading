"""K533. Distribution of turnover over observed intervals only."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug528_530 as day
from .peers518 import root
from .krug111_113 import DIR,XG

SIGNALS = ['distance','transport','flat']
FEATURES = ['B','speed']+SIGNALS
EXTRA = ('sources.csv',)
COLUMNS = ['ticker','timestamp','open','high','low','close','volume']


def read(ticker,end,reference):
    path = DIR/f'{ticker}.parquet'
    if end not in day.audit.ENDS or not path.resolve().is_relative_to(XG.resolve()):
        raise ValueError('scope')
    a = pd.read_parquet(path,columns=COLUMNS[1:],filters=[
        ('timestamp','>=',pd.Timestamp('2014-01-01')),
        ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))])
    a = a.assign(ticker=ticker)[COLUMNS].sort_values('timestamp').reset_index(drop=True)
    a = a.astype({'timestamp':'datetime64[ns]',**{k:'float64' for k in COLUMNS[2:]}})
    if a.timestamp.duplicated().any() or not a.timestamp.dt.normalize().between('2014-01-01',end).all():
        raise ValueError('calendar')
    yr = a.timestamp.dt.year
    for block,ix in {'A':yr<=2015,'B':yr==2016,'C':yr<=2017,'D':yr==2018}.items():
        if block in 'CD' and end<'2018-12-31':
            continue
        row = reference.loc[(block,ticker)]
        if ix.sum()!=row.rows or day.audit.digest(a[ix])!=row.sha256_normalized:
            raise ValueError(('S02',block,ticker))
    return a


def ratio(a):
    s = a.sum(1,keepdims=True)
    return np.divide(a,s,out=np.zeros_like(a),where=s>0)


def measures(v,r,c):
    obs = np.isfinite(v)
    vol = np.where(obs,v,0.)
    sq = np.where(obs,r,0.)
    good = (obs.sum(1)>=24)&(vol.sum(1)>0)&(sq.sum(1)>0)
    distance = 1-(np.sqrt(ratio(vol)*ratio(sq))).sum(1)
    prev = np.vstack((np.full((1,v.shape[1]),np.nan),v[:-1]))
    common = obs&np.isfinite(prev)
    va,vb = np.where(common,v,0.),np.where(common,prev,0.)
    both = (common.sum(1)>=24)&(va.sum(1)>0)&(vb.sum(1)>0)
    gap = np.abs(np.cumsum(ratio(va)-ratio(vb),axis=1)[:,:-1]).mean(1)
    pair = obs[:,1:]&obs[:,:-1]
    stale = pair&(c[:,1:]==c[:,:-1])
    weight = np.where(pair,v[:,1:],0.)
    use = (pair.sum(1)>=24)&(weight.sum(1)>0)
    excess = (ratio(weight)*stale).sum(1)-stale.sum(1)/np.maximum(pair.sum(1),1)
    return np.column_stack([np.where(mask,val,np.nan) for mask,val in
                           ((good,distance),(both,gap),(use,excess))])


def daily(bars,dates):
    time = bars.timestamp
    minute = time.dt.hour*60+time.dt.minute
    ix = minute.between(600,1100)
    p = bars[ix]
    v = p.close*p.volume
    r = np.log(p.close/p.open)**2
    if (minute[ix]%10).any() or (time[ix].dt.second!=0).any() or not (
            np.isfinite(v+r)&v.ge(0)&p.close.gt(0)&p.open.gt(0)&p.high.ge(p.low)&p.low.gt(0)).all():
        raise ValueError('invalid bars')
    row = pd.Index(dates).get_indexer(time[ix].dt.normalize())
    col = ((minute[ix]-600)//10).to_numpy()
    ok = row>=0
    def grid(a):
        y = np.full((len(dates),51),np.nan)
        y[row[ok],col[ok]] = a.to_numpy()[ok]
        return y
    res = measures(grid(v),grid(r),grid(p.close))
    return np.vstack((np.full((1,3),np.nan),res[:-1]))


@lru_cache(None)
def prepare(end):
    x,z,_ = day.prepare(end)
    ref = pd.read_csv(day.ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    x = x.copy()
    lag = x.groupby('ticker').rv.shift()
    x['speed'] = (lag-x.B)/(lag+x.B)
    x[SIGNALS] = np.nan
    inputs = []
    for t,q in x.groupby('ticker'):
        bars = read(t,end,ref)
        inputs.append(dict(end=end,ticker=t,rows=len(bars),sha256=day.audit.digest(bars)))
        x.loc[q.index,SIGNALS] = daily(bars,q.date)
    z = z.merge(x[day.KEY+FEATURES[1:]],on=day.KEY,validate='many_to_one')
    return x,z,inputs


def sources(ends,path,check):
    rows = [r for end in ends for r in prepare(end)[2]]
    day.save(path/'sources.csv',pd.DataFrame(rows).to_csv(index=False),check)


def coefficient(x,r):
    return root(x,r) if x.any() else 0.


def estimate(x,r,m):
    ok = np.isfinite(m)
    if not ok.any():
        return (0.,0.,0.,0.,0)
    a,b = x[ok],m[ok]
    slope = ((a-a.mean())*(b-b.mean())).sum()/(22+((a-a.mean())**2).sum())
    s = b-b.mean()-slope*(a-a.mean())
    return a.mean(),b.mean(),slope,coefficient(s,r[ok]),len(a)


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    params = {}
    for (h,t),g in z[(z.tp<cut)&~z.drop_train].groupby(['h','ticker']):
        r = (g.y/(g.B*model[h].loc[t,22])).to_numpy()
        x = g.speed.to_numpy()
        delta = coefficient(x,r)
        for k,m in zip(day.K,SIGNALS):
            params[h,t,k] = (delta,*estimate(x,r*np.exp(-delta*x),g[m].to_numpy()))
    return model,params


def adjust(q,h,model):
    stat,params = model
    f = q.B*q.ticker.map(stat[h][22])
    v = pd.DataFrame({0:f,'v0':f})
    details = []
    for k,m in zip(day.K,SIGNALS):
        for t,g in q.groupby('ticker'):
            delta,a,b,slope,gamma,n = params.get((h,t,k),(0.,0.,0.,0.,0.,0))
            d = f.loc[g.index]*np.exp(delta*g.speed)
            s = g[m]-b-slope*(g.speed-a)
            shift = gamma*s.fillna(0.)
            v.loc[g.index,f'd{k}'] = d
            v.loc[g.index,k] = d*np.exp(shift)
            details.append(dict(h=h,ticker=t,k=k,n=n,delta=delta,gamma=gamma,slope=slope,
                                available=int(s.notna().sum()),changed=int((shift.abs()>1.e-12).sum())))
    return v,details


if __name__=='__main__':
    check = '--check' in sys.argv
    day.early(530,sys.modules[__name__],check)
    sources(day.audit.ENDS[:2],day.ROOT/'early_530',check)
