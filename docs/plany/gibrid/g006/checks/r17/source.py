"""Independent K621 adapter. Never invoked by import or synthetic tests.
History requires an externally issued permit; old author modules are not used.
"""
from pathlib import Path
import sys
import hashlib
import json
from datetime import datetime
import numpy as np
import pandas as pd
from timeline import NAMES

HERE=Path(__file__).resolve().parent
G006=HERE.parents[1]
PROVERKA=G006.parent/'proverka'
REPO=G006.parents[3]
CARD='docs/plany/gibrid/g006/reserve/R17.md'
RAW=REPO.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'


def require_permit():
    p=HERE/'HISTORY_PERMIT.json'
    if not p.exists():raise PermissionError('parent historical signal and explicit permit required')
    j=json.loads(p.read_text())
    if j.get('permission')!='R17_SOURCE_AND_EARLY' or j.get('card_commit')!='6db18cab5':
        raise PermissionError('invalid R17 historical permit')


def core():
    require_permit()
    # Only previously independent K621/K617 implementations, not author functions.
    sys.path.insert(0,str(PROVERKA))
    import core614
    import core616
    return core614,core616


def read_before(c):
    require_permit()
    end=pd.Timestamp(c)
    if not pd.Timestamp('2014-01-01')<end<=pd.Timestamp('2019-01-01'):
        raise PermissionError('only approved early prefixes')
    raw=pd.read_parquet(RAW,columns=['ticker','date','rv'],
        filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<',end),('ticker','in',list(NAMES))])
    if not(raw.date<end).all()or raw.duplicated(['ticker','date']).any():
        raise AssertionError('physical prefix/unique-key violation')
    return raw.sort_values(['ticker','date']).reset_index(drop=True)


def scan_prefix(year):
    """Separated full-prefix scanner; no frame is returned to fit/query."""
    require_permit()
    if year not in (2016,2018):raise PermissionError('prefix')
    raw=pd.read_parquet(RAW,columns=['ticker','date','rv','jump','bv'],
        filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<',pd.Timestamp(year+1,1,1)),('ticker','in',list(NAMES))])
    raw=raw.sort_values(['ticker','date']).reset_index(drop=True)
    expected=json.loads((HERE/'PUBLISHED_SHA.json').read_text())['S01']
    results=[]
    for name in NAMES:
        sub=raw[raw.ticker==name]
        got=hashlib.sha256(pd.util.hash_pandas_object(sub,index=False).to_numpy().tobytes()).hexdigest()
        assert got==expected[str(year)][name]
        results.append(dict(year=year,ticker=name,sha256=got))
    return results


def current_ready(axes,s,first,params_ready):
    s=np.datetime64(s,'D');first=np.datetime64(first,'D')
    if not params_ready:return False
    previous=[]
    for days,y in axes:
        j=days.searchsorted(s)-1
        if j<0 or y[j]<=0 or not np.isfinite(y[j]):return False
        previous.append(days[j])
    return len(set(previous))==1 and previous[0]>=first


class Teacher:
    """Frozen K617 direct-Y parameters, reconstructed from closed quarters."""
    def __init__(self,cut):
        require_permit();self.cut=np.datetime64(cut,'D');self.c,self.d=core()
        prior=[];extra=[]
        # New physical fit read, never the full source scanner frame.
        raw=read_before(cut)
        periods=pd.period_range('2014Q4',pd.Timestamp(cut)-pd.Timedelta(days=1),freq='Q')
        for period in periods:
            begin=np.datetime64(period.start_time,'D')
            stop=np.datetime64((period+1).start_time,'D')
            assert stop<=self.cut
            frame=raw[raw.date<pd.Timestamp(stop)]
            axes=self.c.axis(frame)
            days=np.unique(frame.loc[frame.date>=pd.Timestamp(begin),'date'].to_numpy(dtype='datetime64[D]'))
            pack=self.c.signals(axes,begin,days)
            X,intervals,Q,at=self.c.features(axes,days,pack,True)
            h=22;m=2
            prior.extend(self.c.archive(axes,days,h,X[:,:,:,m],pack[1][:,:,m]))
            extra.append((Q[:,:,:,m],at,X[days.searchsorted(at),:,1:,m]))
        dates,v,x,y,w,q,at,orig=self.c.assembled(prior,extra,self.cut)
        self.n_dates=len(dates);self.n_trans=len(at)
        self.params_ready=min(self.n_dates,self.n_trans)>=22
        self.beta,_,self.grad=self.c.optimize(x,y,w,self.params_ready)
        self.first=None

    def issue(self,s,first_block_day):
        """No target, Y_s or own-session flag supplied to query."""
        require_permit();s=np.datetime64(s,'D')
        if s<self.cut:raise ValueError('query before frozen model')
        raw=read_before(str(s));axes=self.c.axis(raw)
        first=np.datetime64(first_block_day,'D')
        days=np.unique(np.array([first,s],dtype='datetime64[D]'))
        pack=self.c.signals(axes,self.cut,days)
        # Historical states only; the common-u rule is explicit and independent.
        ready=current_ready(axes,s,first,self.params_ready)
        if ready:
            X,_,_,_=self.c.features(axes,days,pack,False)
            vec=X[-1,:,1:,2]
            T=pack[1][-1,:,2]*np.exp(np.einsum('ni,i->n',vec,self.beta))
        else:T=pack[1][-1,:,2].copy()
        return [dict(ticker=n,s=str(s),B=float(pack[2][-1,i]),XP=float(pack[1][-1,i,2]),
                     T=float(T[i]),ready_T=bool(ready))for i,n in enumerate(NAMES)]
