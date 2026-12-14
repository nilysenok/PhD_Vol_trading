"""Independent attribution of already saved forecasts, DEEP_309; no forecasts."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[4]
DOC=REPO/'docs/plany/gibrid';DATA=REPO/'data/regen/gl3v_gibrid'
BASE='H152_P22';KEY=['ticker','date','tp','rv','state',BASE,'f_harj']
VALUES=['n','dq','dmse','dmae','gain','harm','fixed','new']
INTEGERS={'n','fixed','new','any_win','all_win'}


def contributions(p,f):
    p=p.reset_index(drop=True);f=np.asarray(f,float);rv=p.rv.to_numpy(float);base=p[BASE].to_numpy(float)
    assert p.ticker.nunique()==17 and not p.duplicated(['ticker','date']).any()
    assert not p.duplicated(['ticker','tp']).any()
    assert np.isfinite(np.column_stack([rv,base,f])).all() and (np.column_stack([rv,base,f])>0).all()
    count=p.groupby('ticker').ticker.transform('size').to_numpy();w=1/(17*count)
    z0=rv/base;z=rv/f
    # Frozen numerical definition from executor, including operation order.
    l0=w*(z0-np.log(z0)-1);ln=w*(z-np.log(z)-1);delta=ln-l0
    e0=np.abs(rv-base);e=np.abs(rv-f)
    large=z0>=4;large_count=pd.Series(large).groupby(p.tp).transform('sum').to_numpy()
    shock=np.full(len(p),'rest',dtype=object)
    shock[large&(large_count==1)]='single'
    shock[large&(large_count>=2)&(large_count<=5)]='few'
    shock[large&(large_count>=6)]='many'
    move=np.full(len(p),'same',dtype=object);move[f>base]='up';move[f<base]='down'
    axes=dict(year=p.date.dt.year.astype(str).to_numpy(),month=p.date.dt.strftime('%Y-%m').to_numpy(),
              ticker=p.ticker.to_numpy(),state=p.state.astype(str).to_numpy(),shock=shock,direction=move)
    values=np.column_stack([np.ones(len(p)),delta,(e*e-e0*e0)/len(p),(e-e0)/len(p),
                            np.maximum(-delta,0.),np.maximum(delta,0.),large&(z<4),(~large)&(z>=4)])
    step=np.log(f/base);stable=w*(z0*np.expm1(-step)+step)
    numerical=dict(maximum_stable_difference=float(np.max(np.abs(delta-stable))),
                   conventional_zero_stable_nonzero=int(((delta==0)&(stable!=0)).sum()),
                   opposite_nonzero_signs=int(((delta*stable)<0).sum()))
    return values,axes,l0,e0,e,numerical


def grouped(values,axes):
    rows=[]
    for axis,keys in axes.items():
        unique,inverse=np.unique(keys,return_inverse=True)
        sums=np.column_stack([np.bincount(inverse,weights=values[:,j],minlength=len(unique)) for j in range(len(VALUES))])
        rows.extend(dict(axis=axis,key=str(key),**dict(zip(VALUES,result))) for key,result in zip(unique,sums))
    return rows


def dm_stats(p,f,h):
    count=p.groupby('ticker').ticker.transform('size').to_numpy();w=1/(17*count)
    rv=p.rv.to_numpy(float);z=rv/np.asarray(f,float);zh=rv/p.f_harj.to_numpy(float)
    d=w*((zh-np.log(zh)-1)-(z-np.log(z)-1))
    daily=pd.Series(d).groupby(p.date.reset_index(drop=True)).sum().to_numpy()
    T=len(daily);lag=max(h-1,int(4*(T/100)**(2/9)));center=daily-daily.mean()
    long_run=float(np.dot(center,center)/T)
    for j in range(1,lag+1):long_run+=2*(1-j/(lag+1))*float(np.dot(center[j:],center[:-j]))/T
    statistic=float(daily.mean()/np.sqrt(long_run/T))
    return dict(mean=float(daily.mean()),lrv=long_run,dm=statistic)


@lru_cache(None)
def baseline(period,h):
    p=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet',columns=KEY).reset_index(drop=True)
    assert p.date.dt.year.between(2017,2025).all() if period=='full' else p.date.dt.year.eq(2019).all()
    return p


@lru_cache(None)
def forecast(n,k,period,h):
    name=f'H{n}_P{k}';p=baseline(period,h)
    saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet',columns=KEY+[name]).reset_index(drop=True)
    pd.testing.assert_frame_equal(p,saved[KEY],check_exact=True)
    return saved[name].to_numpy(float)


def old_dm(n,name,h):
    p=pd.read_csv(DOC/f'krug_{n}/ZNACH.csv').set_index(['period','h','pravilo'])
    return p.loc[('full',h,name),['mean_d','lrv','dm']].to_numpy(float)


def joint(p,loss0,changes):
    changes=np.asarray(changes,float);assert changes.shape==(len(p),3)
    gains=np.maximum(-changes,0.);wins=(changes<0);union=wins.any(axis=1)
    days=np.unique(p.date.to_numpy());inverse=np.searchsorted(days,p.date.to_numpy())
    daily=np.column_stack([np.bincount(inverse,weights=changes[:,j],minlength=len(days)) for j in range(3)])
    center=daily-daily.mean(axis=0);cross=center.T@center
    corr=np.divide(cross,np.sqrt(np.outer(np.diag(cross),np.diag(cross))),out=np.full((3,3),np.nan),where=np.outer(np.diag(cross),np.diag(cross))>0)
    result=dict(any_win=int(union.sum()),all_win=int(wins.all(axis=1).sum()),ceiling=float(np.sum(loss0[union])),
                oracle=float(np.sum(gains.max(axis=1))),c12=corr[0,1],c13=corr[0,2],c23=corr[1,2])
    assert result['all_win']<=result['any_win']<=len(p)
    assert result['oracle']<=result['ceiling']+2e-13
    return result


def compare(expected,stored,keys):
    actual=stored.set_index(keys).sort_index();own=pd.DataFrame(expected).set_index(keys).sort_index()
    assert len(own)==len(actual) and set(own.index)==set(actual.index)
    maximum=0.;cells=0
    for col in own:
        x=own[col].to_numpy(float);y=actual.loc[own.index,col].to_numpy(float)
        if col in INTEGERS:np.testing.assert_array_equal(x,y)
        else:np.testing.assert_allclose(x,y,rtol=2e-11,atol=2e-14,equal_nan=True,err_msg=col)
        if np.any(np.isfinite(x)):maximum=max(maximum,float(np.nanmax(abs(x-y))))
        cells+=len(x)
    return cells,maximum


def audit(n):
    folder=DOC/f'deep_{n}';summaries=[];groups=[];joints=[];numerical=[]
    for period in ('full','T2019'):
        for h in (1,5,22):
            p=baseline(period,h)
            for k in (5,22,63):
                name=f'H{n}_P{k}';f=forecast(n,k,period,h);v,axes,l0,e0,e,noise=contributions(p,f)
                meta=dict(rule=name,period=period,h=h)
                groups.extend(dict(**meta,**g) for g in grouped(v,axes))
                summary=dict(**meta,**dict(zip(VALUES,v.sum(axis=0))),rmse0=float(np.sqrt(np.mean(e0*e0))),
                             rmse=float(np.sqrt(np.mean(e*e))),mae0=float(e0.mean()),mae=float(e.mean()))
                for axis in axes:
                    own=[row for row in groups if all(row[k2]==value for k2,value in meta.items()) and row['axis']==axis]
                    np.testing.assert_allclose([sum(r[c] for r in own) for c in VALUES],v.sum(axis=0),rtol=2e-12,atol=2e-13)
                assert np.isclose(summary['harm']-summary['gain'],summary['dq'],atol=2e-14)
                if period=='full':
                    for source,rule,pred,suffix in [(152,BASE,p[BASE].to_numpy(), '0'),(n,name,f,'')]:
                        stat=dm_stats(p,pred,h)
                        np.testing.assert_allclose(list(stat.values()),old_dm(source,rule,h),rtol=2e-11,atol=2e-14)
                        summary.update({key+suffix:value for key,value in stat.items()})
                else:summary.update({key:np.nan for key in ('mean0','mean','lrv0','lrv','dm0','dm')})
                summaries.append(summary);numerical.append(dict(**meta,**noise))
                if n%3==2:
                    changes=np.column_stack([contributions(p,forecast(i,k,period,h))[0][:,1] for i in (n-2,n-1,n)])
                    joints.append(dict(k=k,period=period,h=h,**joint(p,l0,changes)))
    cells,maximum=compare(summaries,pd.read_csv(folder/'SUMMARY.csv'),['rule','period','h'])
    cnt,diff=compare(groups,pd.read_csv(folder/'GROUPS.csv',dtype={'key':str}),['rule','period','h','axis','key']);cells+=cnt;maximum=max(maximum,diff)
    if joints:
        cnt,diff=compare(joints,pd.read_csv(folder/'JOINT.csv'),['k','period','h']);cells+=cnt;maximum=max(maximum,diff)
    register=pd.read_csv(folder/'REGISTER.csv');assert len(register)==1
    assert register.iloc[0].to_dict()==dict(round=n,rows=len(summaries),groups=len(groups),joint=len(joints),openings=0)
    pd.DataFrame(numerical).to_csv(DOC/f'proverka/DEEP_NUMERICAL_{n}.csv',index=False)
    print(json.dumps(dict(round=n,status='PASS',summaries=len(summaries),groups=len(groups),joint=len(joints),
        scalar_comparisons=cells,maximum_difference=maximum,diagnostic_openings=0,new_forecasts=0),ensure_ascii=False),flush=True)


if __name__=='__main__':
    import sys
    for number in map(int,sys.argv[1:]):audit(number)
