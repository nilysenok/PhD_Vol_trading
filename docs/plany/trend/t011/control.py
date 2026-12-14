"""Reconstruct fixed 131 H1 in development only, using the original monetary library."""
import io
import sys
import tarfile
import numpy as np
import pandas as pd
from accept import HERE, R50
sys.path.insert(0,str(HERE.parents[3]/'scripts/trend'))
import cel_dannye as D
import cel_dannye3 as D3
import cel_metr as M
import cel_kal as K

LABEL='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
SOURCE=HERE.parent/'cel'/LABEL/'daily.parquet'
T=D.TICKERS
S=17/3
START=pd.Timestamp('2015-01-05')
END=pd.Timestamp('2021-12-30')


def read_tape():
    archive=HERE.parent/'analiz/evidence/retroC.tar.gz'
    with tarfile.open(archive) as tar:
        f=io.BytesIO(tar.extractfile('retroC/TAPE.parquet').read())
    return pd.read_parquet(f,filters=[('day','<=',END),('book','=','S3h')],
        columns=['ticker','day','c_real','o_real','div_aftertax','source_bar_start_label'])


def s4():
    with tarfile.open(R50.parent/'train/daily.tar.gz') as tar:
        f=io.BytesIO(tar.extractfile('ROUND50_PRODUCER_ACTUAL/G50A-a2+dv.parquet').read())
    q=pd.read_parquet(f,filters=[('date','<=',END)])
    assert q.date.min()==START and q.date.max()==END
    return q.sort_values(['date','ticker']).reset_index(drop=True)


def raw_signal(b,n=50):
    high=pd.Series(b.h).rolling(n).max().shift().values
    low=pd.Series(b.l).rolling(n).min().shift().values
    break_up=b.c>high
    break_down=b.c<low
    channel=pd.Series(np.where(break_up,1.,np.where(break_down,0.,np.nan))).ffill().fillna(0.).values
    last=np.r_[b.day[1:]!=b.day[:-1],True]
    state=pd.Series(np.where(last | (channel>0),channel,np.nan)).ffill().fillna(0.).values
    return state,high,low,channel


def table(w,nxt):
    i,j=np.where(w.M & (w.dates>=START.to_datetime64())[:,None])
    return pd.DataFrame(dict(date=pd.to_datetime(w.dates[i]).as_unit('ns'),ticker=np.array(T)[j],
        pos=w.P[i,j],g_close=w.G[i,j],g_next=nxt.G[i,j],cost=w.C[i,j],entries=w.E[i,j],scale=S))


def evaluate(m,pos):
    series={t:M.bar_series(m.bars['H1'][t],pos[t]*S) for t in T}
    w,nxt=[M.to_wide(m,'H1',series,k) for k in ('close','next')]
    w.scale=nxt.scale=S
    return w,nxt,table(w,nxt)


class Fixed:
    def __init__(self):
        h=D3.read_hourly('razrabotka')
        idx=D.read_imoex('razrabotka')
        rate=D.read_rate('razrabotka')
        m=D3.build_market3(h,idx,last=END,rate=rate)
        self.m=m
        self.ds=pd.DatetimeIndex(m.cal['D'])
        ds=self.ds
        self.market=idx.reindex(ds,method='ffill')
        self.month=ds.to_period('M')
        self.reset=~self.month.duplicated()
        self.start=np.maximum.accumulate(np.where(self.reset,np.arange(len(ds)),0))
        tape=read_tape()
        self.signal={}
        self.labels={}
        self.on=np.zeros((len(ds),17),bool)
        self.hh=np.full((len(ds),17),-np.inf)
        self.passed=np.zeros_like(self.on)
        self.close=np.full_like(self.hh,np.nan)
        self.last=np.zeros_like(self.hh,dtype=int)
        self.fresh=np.zeros_like(self.on)
        self.rf=np.cumsum(np.log1p(rate/365)).reindex(ds).values
        assert np.isfinite(self.rf).all() and ds.max()==END
        for j,t in enumerate(T):
            b=m.bars['H1'][t]
            g=tape[tape.ticker==t].sort_values('source_bar_start_label')
            labels=h.loc[h.ticker==t,'datetime'].values
            assert np.array_equal(labels,g.source_bar_start_label.values)
            assert np.array_equal(b.c,g.c_real.values) and np.array_equal(b.o,g.o_real.values)
            b.div=g.div_aftertax.values
            self.labels[t]=labels
            self.signal[t]=raw_signal(b)
            d=m.bars['D'][t]
            z=pd.Series(d.c)
            a=np.searchsorted(d.days,ds.values.astype('datetime64[D]'),side='right')-1
            near=z/z.rolling(126).max()
            ok=z.pct_change(63)>np.expm1(pd.Series(self.rf[d.cal]).diff(63).fillna(np.inf))
            self.close[:,j]=np.where(a>=0,d.c[a],np.nan)
            self.hh[:,j]=near.fillna(-np.inf).values[a]
            self.hh[a<0,j]=-np.inf
            self.passed[:,j]=(a>=0)&ok.values[a]
            self.fresh[d.cal,j]=True
            k=np.searchsorted(b.day,ds.values.astype('datetime64[D]'),side='right')-1
            self.last[:,j]=k
            self.on[:,j]=(k>=0)&(self.signal[t][0][k]>0)
        self.rank=(-self.hh).argsort(axis=1,kind='stable').argsort(axis=1)
        self.pick=(self.rank<3)&self.passed
        self.seat=self.pick[self.start-1].copy()
        self.seat[self.start==0]=False
        self.seat[ds<START]=False
        self.held=self.seat & self.on
        self.base={t:self.signal[t][0]*self.seat[m.bars['H1'][t].cal[m.bars['H1'][t].didx],j] for j,t in enumerate(T)}
        self.w,self.nxt,self.ref=evaluate(m,self.base)
        ref=pd.read_parquet(SOURCE,filters=[('date','<=',END)]).sort_values(['date','ticker']).reset_index(drop=True)
        assert ref[['date','ticker']].equals(self.ref[['date','ticker']])
        self.error=float(abs(ref.iloc[:,2:]-self.ref.iloc[:,2:]).max().max())
        diff=abs(ref.pos-self.ref.pos)>1e-12
        if diff.any(): print(diff.sum(), ref.loc[diff].head(4),self.ref.loc[diff].head(4))
        if self.error>1e-12: raise ValueError(self.error)
        self.s4=s4()
        self.s4.date=self.s4.date.astype("datetime64[ns]")
        assert self.s4[['date','ticker']].equals(ref[['date','ticker']])
        self.row=ds>=START
        self.prior=np.roll(self.held,1,axis=0)
        self.drop=self.prior & ~self.seat & self.reset[:,None]
        self.ret=pd.DataFrame(self.close).pct_change(fill_method=None).values
        self.rr=pd.DataFrame(self.close).pct_change(2,fill_method=None).values


def census(f):
    r=f.rank
    j=r.argmin(axis=1)
    i=np.arange(len(j))
    full=f.held.sum(1)==3
    ext=(np.roll(r,1,axis=0)>=3)&(np.roll(r,2,axis=0)>=3)
    tie=(f.hh==f.hh.max(axis=1)[:,None]).sum(1)>1
    leader=full & (ext & ~f.held & f.on & f.passed)[i,j]
    worst=np.where(f.held,r,-1).argmax(1)
    lost=(r[i,worst]>=3)&(f.rr[i,worst]<np.expm1(f.rf-np.roll(f.rf,2)))
    ok=leader & ~tie & lost
    compete=full & (f.pick&~f.held&f.on).any(1)
    out={}
    for name,part in [('H1',f.ds.year<2019),('H2',f.ds.year>=2019)]:
        m=part&f.row
        d={}
        for k,b in dict(all=m,full=full,competition=compete,leader=leader,tied=leader&tie,
                        valid=ok,rank_exit=f.drop.any(1),empty=~f.held.any(1),no_seats=f.seat.sum(1)<3,
                        other=(f.on&f.passed&~f.seat).any(1)&~full).items():
            d[k]=[int((b&m).sum()),len(f.month[b&m].unique())]
        d['slots']=int((f.drop&m[:,None]).sum())
        d['period_net_pp']=float((f.w.G-f.w.C)[m].sum()/17*100)
        d['n_buys']=int(np.round(f.w.E[m].sum()/S))
        out[name]=d
    return out


if __name__=='__main__':
    f=Fixed()
    print("identity", f.error, f.s4.shape, f.s4.columns)
    print(census(f))
