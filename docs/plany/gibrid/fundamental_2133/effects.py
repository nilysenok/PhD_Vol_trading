"""Paired comparisons on common target dates and exact support bounds for fixed corrections."""
import sys
import numpy as np
import pandas as pd
from . import inputs,extend,release
from .inputs import HERE,bank,settlement
from ..waves_1634 import screen
from ..waves_884.stress import blocks

OUT=release.OUT
LABELS=('unknown','quiet','ongoing','return','start')


def contrasts():
    C=np.eye(10)
    labels=[]
    matrix=[]
    for a,b in [(4,0),(1,0),(2,1),(4,2),(4,3)]:
        for j in (0,1):
            t=2*a+j
            u=2*b+j
            labels.append(f'{2134+t}-{2134+u}')
            matrix.append(C[t]-C[u])
    for u in range(0,10,2):
        labels.append(f'{2135+u}-{2134+u}')
        matrix.append(C[u+1]-C[u])
    labels.append('interaction')
    matrix.append(C[9]-C[8]-C[1]+C[0])
    return labels,np.stack(matrix)


def increments(y,v,f):
    good=y>0
    w=good/(17*good.sum(0))
    r=np.where(good,y,1.)/f
    q=w[None]*(r-1.-np.log(r))
    dates=np.unique(v[good])
    pos=dates.searchsorted(v[good])
    bydate=np.stack([np.bincount(pos,row[good],minlength=len(dates)) for row in q])
    return q,dates,bydate


def paired(year,values,days,estimates):
    lab,matrix=contrasts()
    dates=np.unique(np.concatenate(days))
    p=np.zeros((len(lab),22,len(dates)))
    for h,(v,d) in enumerate(zip(values,days)):
        p[:,h,dates.searchsorted(d)]=np.dot(matrix,v)
    np.testing.assert_allclose(p.sum(2),np.dot(matrix,estimates),rtol=0,atol=2e-13)
    p=np.concatenate([p,p.mean(axis=1,keepdims=True)],axis=1)
    # Columns are complete contrasts, rows are dates of the realized variance.
    mat=p.reshape(-1,len(dates)).T
    mean=mat.sum(0)
    rng=np.random.default_rng(int(year)+2134)
    cross={}
    for length in (5,22,44):
        count=blocks(len(dates),length,rng)
        samples=np.dot(count,mat-mat.mean(0))
        se=samples.std(0,ddof=1)
        z=np.divide(abs(samples),se,out=np.zeros_like(samples),where=se>1e-14)
        threshold=np.quantile(z.max(1),1-.05/6)
        cross[length]=se*threshold
    out=[]
    for j,diff in enumerate(mean):
        a,b=divmod(j,23)
        width=max(x[j] for x in cross.values())
        row=mat[:,j]
        info=dict(year=year,contrast=lab[a],h=b+1 if b<22 else 0,delta=diff,lower=diff-width,upper=diff+width,
                  days=len(dates),best_day=str(dates[row.argmin()]),rest5=diff-np.sort(row)[:5].sum())
        info.update({f'half_{n}':val[j] for n,val in cross.items()})
        out.append(info)
    return out


def events(hist,s,h,y):
    # All states constructed after release. Uses only days up to each realized target.
    status=np.zeros_like(y,dtype=int)
    start=np.zeros_like(y,dtype=int)
    for i,(d,r) in enumerate(hist):
        win=np.lib.stride_tricks.sliding_window_view(r,23)
        past=win[:,:22]
        mean=np.maximum(past,0).sum(1)/np.maximum(1,(past>0).sum(1))
        active=np.zeros(len(d),dtype=int)-1
        active[22:]=np.where((win[:,22]>0)&(mean>0),
                             win[:,22]>(2+1e-10)*mean,-1)
        take=y[:,i]>0
        j=d.searchsorted(s[take])
        np.testing.assert_array_equal(d[j],s[take])
        window=active[j[:,None]+np.arange(-1,h+1)]
        begin=window[:,0]
        start[take,i]=begin
        state=np.where(window[:,-1]==0,1,np.where(begin==0,4,np.where((window==1).all(1),2,3)))
        status[take,i]=np.where((window<0).any(1),0,state)
    return status,start


def bounds(key,src,X,q,f,y):
    w,lim,best,valid,prices=screen.reference(src)
    rmse,mae=np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]
    self_=X[:,:,7:10].sum(2)>0
    other=X[:,:,10]>0
    scopes={'sustained':X[:,:,8:10].sum(2)>0,'self':self_,'peer':other,
            'either':self_|other,'neither':~(self_|other)}
    out=[]
    for label,mask in scopes.items():
        fixed=valid&~mask
        direct=np.where(valid&mask,y,f)
        _,metric=bank.score.metrics(y,direct)
        per=(q*fixed).sum(0)
        error=np.where(fixed,y-f,0)
        loss=per.sum()
        mae0=(abs(error)*w).sum()
        rmse0=np.sqrt((error*error*w*17).sum(0)).mean()
        np.testing.assert_allclose([loss,mae0,rmse0],[metric[k] for k in ('loss','mae','rmse')],atol=1e-12,rtol=0)
        width=int((17*(lim-per)>1e-12).sum())
        ok=int(loss+1e-12<best and mae0<=mae and rmse0<=rmse)
        tag,block,h=key.split('_')
        out.append(dict(branch=tag,block=block,h=int(h),scope=label,mass=w[mask].sum(),width=width,
                        gap=loss-best,rmse=rmse0-rmse,mae=mae0-mae,possible=ok))
    return out


def run(write):
    for name in ('ATTRIBUTION.md','effects.py','result/RECEIPT.json'):
        bank.ref.frozen(HERE/name)
    receipt=bank.read(OUT/'RECEIPT.json')
    for name,sha in receipt['outputs'].items():
        assert bank.ref.digest(OUT/name)==sha
    db,data=inputs.build()
    screen.DATA=db,bank.score.controls(bank.source.OLD)[0]
    lock=bank.read(OUT/'LOCK.json')
    trail=pd.read_csv(OUT/'trail.csv')
    prices=screen.DATA[1]
    uncertainty,channels,oracles,sensitivity=[],[],[],[]
    with np.load(OUT/'parameters.npz',allow_pickle=False) as coeff:
        for key in data:
            tag,block=key.split('_')
            if '2014' in block:
                continue
            B,X,_,_=data[key][0]
            current=[extend.extend(B,X,1,i) for i in [0,1]]
            fit=[coeff[f'{key}_{n}'] for n in range(2134,2144)]
            f=np.stack([B[...,None]*np.exp(np.einsum('tij,hj->tih',current[i%2],b)) for i,b in enumerate(fit)])
            annual='Q' not in key
            values,dates,losses=[],[],[]
            for h in range(1,23):
                k=key+'_'+str(h)
                forecasts=f[:,:,:,h-1]
                assert [release.HASH(p) for p in forecasts]==[lock[k]['forecasts'][str(n)] for n in range(2134,2144)]
                if not annual and h not in inputs.ANCHORS:
                    continue
                y,v=release.truth(key,h,data,db)
                q,d,z=increments(y,v,forecasts)
                if annual:
                    values.append(z)
                    dates.append(d)
                    losses.append(z.sum(1))
                    for i,beta in enumerate(fit):
                        b=beta[h-1]
                        sensitivity.append(dict(round=2134+i,year=block,h=h,common=1+b[45]+b[46],
                            relative=1+b[45]-b[46]/16,onset=b[7],age2=b[8],age3=b[9],other=b[10]))
                if h not in inputs.ANCHORS:
                    continue
                oracles+=bounds(k,db[k],X,q[8],forecasts[8],y)
                if not annual:
                    continue
                valid=y>0
                w=valid/(valid.sum(0)*17)
                chosen=db[k]['V'][bank.N.index('DYN842_J')]
                dyn=w*bank.score.metrics(y,chosen)[0]
                assert abs(dyn.sum()-prices[k]['DYN842_J'][0])<1e-12
                status,initial=events(settlement.history(tag,False),db[k]['s'],h,y)
                age=np.sum((X[:,:,7:10]>0)*np.arange(1,4),axis=2)
                assert np.all((age[valid]>0)==(initial[valid]==1))
                for label in ('age','target'):
                    for j in range(4 if label=='age' else 5):
                        mask=valid&((age if label=='age' else status)==j)
                        channels.append(dict(year=block,h=h,axis=label,group=str(j) if label=='age' else LABELS[j],
                            cells=int(mask.sum()),mass=w[mask].sum(),loss=q[8][mask].sum(),
                            vs_direct=(q[8]-q[0])[mask].sum(),vs_dyn=(q[8]-dyn)[mask].sum(),
                            vs_neutral=(q[8]-q[2])[mask].sum(),extra=(q[9]-q[8])[mask].sum()))
            if annual:
                yearly=trail[trail.block==block].pivot(index='round',columns='h',values='loss')
                np.testing.assert_allclose(yearly.to_numpy(),np.stack(losses).T,atol=1e-12,rtol=0)
                uncertainty+=paired(block,values,dates,yearly.to_numpy())
    t=pd.DataFrame(oracles)
    cols=['branch','h','scope']
    q=t.block.str.contains('Q')
    tab=t[~q].set_index(cols).join(t[q].groupby(cols).possible.sum().rename('quarters')).reset_index()
    tab['can']=((tab.possible==1)&(tab.width>=9)&(tab.quarters>=np.where(tab.branch=='full',3,9))).astype(int)
    print(tab.groupby('scope').can.sum())
    for name,rows in [('bands',uncertainty),('channels',channels),('areas',oracles),('area_limits',tab),('elasticity',sensitivity)]:
        screen.save(HERE/(name+'.csv'),pd.DataFrame(rows),write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
