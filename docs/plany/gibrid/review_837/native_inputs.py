"""Independent physical RV labels/path support and signed native anchors."""
from pathlib import Path
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1]

def calendar(frame,names,origins,*,targets=True):
    n=len(origins);valid=np.zeros((n,17),bool);B=np.full((n,17),np.nan)
    dates_out=np.full((n,17,3),np.datetime64('NaT'),dtype='datetime64[D]');Y=np.full((n,17,3),np.nan)
    for j,name in enumerate(names):
        a=frame.loc[frame.ticker==name].sort_values('date');d=a.date.to_numpy(dtype='datetime64[D]');rv=a.rv.to_numpy()
        positions=np.searchsorted(d,origins)
        for k,pos in enumerate(positions):
            previous=rv[max(0,pos-22):pos];days=d[max(0,pos-22):pos]
            good=len(previous)==22 and np.isfinite(previous).all() and (previous>0).all()
            if name=='IRAO' and np.any(days==np.datetime64('2015-01-20')):good=False
            valid[k,j]=good
            available=np.isfinite(rv[:pos])&(rv[:pos]>0)
            if name=='IRAO':available&=d[:pos]!=np.datetime64('2015-01-20')
            if available.any():B[k,j]=np.mean(previous) if good else np.mean(rv[:pos][available])
            if targets and pos<len(d) and d[pos]==origins[k]:
                for hi,h in enumerate((1,5,22)):
                    if pos+h<len(d):dates_out[k,j,hi]=d[pos+h];Y[k,j,hi]=rv[pos+h]
    return valid,B,dates_out,Y

def anchors(tag,h):
    year=2016 if tag=='full' else 2018
    blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
    axis=[];values=[]
    for block in blocks:
        with np.load(BASE/f'early_828/evaluate_{tag}_{block}_{h}.npz') as a:
            axis.append(a['s']);values.append(a['L_J'])
    s=np.concatenate(axis);LJ=np.concatenate(values)
    assert len(np.unique(s))==len(s)
    return s,LJ

def audit(a,old,frame,anchor):
    h=int(a['h']);hi=(1,5,22).index(h);s=a['train_s'];idx=a['train_i'];axis,LJ=anchor
    positions=np.searchsorted(axis,s);assert (axis[positions]==s).all()
    canonical=LJ[positions,idx];np.testing.assert_array_equal(canonical,a['train_LJ'])
    unique,inverse=np.unique(s,return_inverse=True)
    valid,B,v,Y=calendar(frame,a['names'],unique)
    np.testing.assert_array_equal(v[inverse,idx],a['train_v'])
    yy=Y[inverse,idx,hi];assert np.isfinite(yy).all() and (yy>0).all()
    assert ((s<v[inverse,idx,0])&(v[inverse,idx,0]<v[inverse,idx,1])&
      (v[inverse,idx,1]<v[inverse,idx,2])&(v[inverse,idx,2]<a['cut'])).all()
    np.testing.assert_allclose(yy/canonical,a['train_r'],atol=1.e-14,rtol=1.e-14)
    np.testing.assert_allclose(yy,a['train_r_source_Y_over_B']*a['train_B'],atol=1.e-14,rtol=1.e-14)
    np.testing.assert_allclose(B[inverse,idx],a['train_B'],atol=1.e-14,rtol=1.e-12)
    np.testing.assert_array_equal(valid[inverse,idx],a['train_pathvalid'])
    query=a['query_s'];qp=np.searchsorted(axis,query);assert (axis[qp]==query).all()
    np.testing.assert_array_equal(LJ[qp],a['query_LJ'])
    qvalid,*_=calendar(frame,a['names'],query,targets=False)
    tag,block,htext=str(old).split('/')[-1][:-4].split('_')
    with np.load(BASE/f'early_828/issue_{tag}_{block}_{h}.npz') as issue:
        np.testing.assert_array_equal(issue['x'],a['query_z'])
        np.testing.assert_array_equal(issue['ok']&qvalid,a['query_valid'])
    with np.load(BASE/f'early_828/{tag}_{block}_{h}_Q.npz') as training:
        np.testing.assert_array_equal(training['x'],a['train_z'])
        np.testing.assert_array_equal(training['i'],idx)
        np.testing.assert_allclose(training['r'],yy/canonical,atol=1.e-14,rtol=1.e-14)
    return yy/canonical
