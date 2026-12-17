"""Independent physical-calendar checks; caller supplies authorized DEV frame."""
import numpy as np
import pandas as pd

def labels(frame,names,origins,h,end):
    y=np.full((len(origins),17),np.nan);v=np.full(y.shape,np.datetime64('NaT','D'))
    for i,name in enumerate(names):
        a=frame[(frame.ticker==name)&(frame.date<=pd.Timestamp(end))].sort_values('date')
        d=a.date.to_numpy('datetime64[D]');r=a.rv.to_numpy()
        for k,s in enumerate(origins):
            j=int(d.searchsorted(s))
            if j<len(d) and d[j]==s and j+h<len(d):y[k,i]=r[j+h];v[k,i]=d[j+h]
    return y,v

def physical(frame,a,h):
    s=a['s'];names=a['names'];cut=a['cut'].item();end=a['end'].item()
    axis=np.sort(frame[(frame.date>=pd.Timestamp(cut))&(frame.date<=pd.Timestamp(end))].date.unique()).astype('datetime64[D]')
    np.testing.assert_array_equal(s,axis)
    y,v=labels(frame,names,s,h,end);np.testing.assert_allclose(a['Y'],y,atol=0,rtol=0,equal_nan=True);np.testing.assert_array_equal(a['v'],v)
    valid=(y>0)&~((names[None,:]=='IRAO')&(v==np.datetime64('2015-01-20')))
    for suffix in ('16','19'):np.testing.assert_array_equal(a['mask'+suffix],valid&a['ready'+suffix])
    base=np.zeros((len(s),17))
    for i,name in enumerate(names):
        p=frame[frame.ticker==name].sort_values('date');d=p.date.to_numpy('datetime64[D]');r=p.rv.to_numpy();ok=np.isfinite(r)&(r>0)
        if name=='IRAO':ok&=d!=np.datetime64('2015-01-20')
        for k,origin in enumerate(s):
            pos=int(d.searchsorted(origin));good=ok[:pos]
            base[k,i]=r[:pos][good].mean()
            if pos>=22 and ok[pos-22:pos].all():base[k,i]=r[pos-22:pos].mean()
    np.testing.assert_allclose(a['B'],base,atol=1e-14,rtol=1e-14)

def target_values(frame,names,s,v,idx,h):
    out=np.empty(len(s));panels={}
    for i,name in enumerate(names):
        p=frame[frame.ticker==name].sort_values('date');panels[i]=p.date.to_numpy('datetime64[D]'),p.rv.to_numpy()
    for k,(origin,target,i) in enumerate(zip(s,v,idx)):
        d,r=panels[int(i)]
        j=int(d.searchsorted(origin));assert j<len(d) and d[j]==origin and j+h<len(d) and d[j+h]==target
        out[k]=r[j+h]
    return out
