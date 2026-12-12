"""К63–65: причинные веса на окне после созревания, по бумаге."""
import numpy as np
import pandas as pd

WINDOWS=(5,22,63)


def softmax(values):
    e=np.exp(values-values.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)


def stable_loss(rv,forecasts):
    z=np.log(rv[:,None]/forecasts)
    return np.expm1(z)-z


def tie_average(rank_weights,sorted_values):
    rows,k=sorted_values.shape
    starts=np.column_stack([np.ones(rows,dtype=bool),sorted_values[:,1:]!=sorted_values[:,:-1]])
    first=np.maximum.accumulate(np.where(starts,np.arange(k)[None,:],0),axis=1)
    ids=np.arange(rows)[:,None]*k+first
    totals=np.bincount(ids.ravel(),weights=rank_weights.ravel(),minlength=rows*k).reshape(rows,k)
    counts=np.bincount(ids.ravel(),minlength=rows*k).reshape(rows,k)
    return np.take_along_axis(totals,first,axis=1)/np.take_along_axis(counts,first,axis=1)


def predict(query,history,names,window,round_n,return_weights=False):
    if window not in WINDOWS or round_n not in (60,61,62):raise ValueError('Неверное фиксированное правило')
    if 'rv' in query or 'tp' in query:raise ValueError('Текущие метки запрещены в запросе')
    q=query.reset_index(drop=True)
    if q.duplicated(['ticker','date']).any():raise ValueError('Повтор запроса')
    forecasts=q[names].to_numpy(dtype=float);k=len(names)
    if k==0 or not (np.isfinite(forecasts)&(forecasts>0)).all():raise ValueError('Текущие прогнозы не полны')
    result=np.empty(len(q));used=np.zeros(len(q),dtype=int);maximum=np.empty(len(q));entropy=np.empty(len(q));leader=np.empty(len(q),dtype=int)
    saved=np.empty_like(forecasts) if return_weights else None
    for ticker,group in q.groupby('ticker',sort=False):
        ix=group.index.to_numpy();current=forecasts[ix]
        hist=history.loc[history.ticker.eq(ticker)&history.tp.lt(group.date.max())&history.rv.notna()].sort_values(['tp','date'],kind='stable')
        if len(hist):
            old=hist[names].to_numpy(dtype=float);rv=hist.rv.to_numpy(dtype=float)
            if not (np.isfinite(old)&(old>0)).all() or not (np.isfinite(rv)&(rv>0)).all():raise ValueError('Некорректная зрелая история')
            loss=stable_loss(rv,old)
            if round_n==61:
                wins=loss==loss.min(axis=1,keepdims=True)
                matrix=wins/wins.sum(axis=1,keepdims=True)
            elif round_n==62:
                order=np.argsort(old,axis=1,kind='stable')
                matrix=np.take_along_axis(loss,order,axis=1)
            else:matrix=loss
            prefix=np.vstack([np.zeros(k),matrix.cumsum(axis=0)])
            end=pd.Index(hist.tp).searchsorted(group.date,side='left')
            start=np.maximum(0,end-window);count=end-start
            total=prefix[end]-prefix[start]
        else:
            total=np.zeros((len(group),k));count=np.zeros(len(group),dtype=int)
        if round_n==61:weights=(1+total)/(k+count[:,None])
        else:weights=softmax(-total)
        if round_n==62:
            order=np.argsort(current,axis=1,kind='stable')
            sorted_values=np.take_along_axis(current,order,axis=1)
            averaged=tie_average(weights,sorted_values)
            weights=np.empty_like(weights);np.put_along_axis(weights,order,averaged,axis=1)
        weights=weights/weights.sum(axis=1,keepdims=True)
        result[ix]=(weights*current).sum(axis=1);used[ix]=count;maximum[ix]=weights.max(axis=1);leader[ix]=weights.argmax(axis=1)
        logw=np.zeros_like(weights);np.log(weights,out=logw,where=weights>0)
        entropy[ix]=-(weights*logw).sum(axis=1)
        if saved is not None:saved[ix]=weights
    diagnostics=dict(history_count=used,max_weight=maximum,entropy=entropy,leading_member=leader)
    return (result,diagnostics,saved) if return_weights else (result,diagnostics)
