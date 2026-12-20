"""Necessary conditions before any release, including date-mass concentration."""
import sys
import numpy as np
import pandas as pd
from .contrast import HERE,put
from . import laws,verify_transfer
from ..fundamental_2133 import inputs,extend,verify_extend,limits
from ..waves_1634 import screen,bank


def envelope(a,d,uniform,protected):
    # a,d: donors x recipient x rank. Missing outcomes have zero mass.
    assert (d.sum(0)>0).all()
    if uniform:
        low=high=a.sum(0)/d.sum(0)
    else:
        share=a/np.where(d>0,d,1.)
        low=np.where(d>0,share,np.inf).min(0)
        high=share.max(0)
        if protected:
            n=len(a)
            starts=np.unique(np.r_[0,np.arange(n-22,0,-22)])
            q=(np.diff(np.r_[starts,n])/n)[:,None,None]
            def bound(z,sign):
                z=np.maximum.reduceat(sign*z,starts,axis=0)
                c=(z*q).sum(0)
                return sign*(c+np.sqrt(((z-c)**2*q).sum(0)))
            low=np.maximum(low,bound(a,-1)/bound(d,1))
            den=bound(d,-1)
            high=np.minimum(high,np.where(den>0,bound(a,1)/np.maximum(den,1.e-14),np.inf))
    assert np.min(high-low)>-1.e-10
    return low,high


def box(train,test,h):
    r,order,_,_=laws.donors(train,h)
    anchor,rank,*_=laws.design(*test,h)
    def sum_pair(z,own):
        a=z[:,:,None]
        return a+np.zeros_like(a.swapaxes(1,2)) if own else a+np.take_along_axis(z,order,1)[:,None,:]
    numbers={}
    for num in range(2147,2154):
        den=sum_pair((r>0).astype(float),num==2149)
        parts=(r,) if num>=2152 else (np.minimum(r,2),np.maximum(r-2,0))
        values=[envelope(sum_pair(z,num==2149),den,(num==2148 and i==0) or (num==2150 and i==1),
                         num!=2151) for i,z in enumerate(parts)]
        low,high=np.sum(values,axis=0)
        numbers[num]=tuple(anchor*t[np.arange(17),rank] for t in (low,high))
    return numbers


def run(write):
    for name in ('BOUNDS.md','MECHANISM.md','laws.py','frontier.py','verify_transfer.py'):
        bank.ref.frozen(HERE/name)
    db,data=inputs.build()
    controls,_=bank.score.controls(bank.source.OLD)
    screen.DATA=db,controls
    rows=[]
    for key in data:
        if '2014' in key:
            continue
        train=inputs.training(data,key,0)
        b,x,y,v=train
        base,query=data[key][0][:2]
        t=extend.extend(base,query,1,0)
        np.testing.assert_allclose(t,verify_extend.extend(*data[key][1][:2],1,0),rtol=1.e-10,atol=1.e-12)
        ratio=np.where(y>0,y/b[...,None],1.)
        costs=[]
        for num in (2144,2145,2146):
            w=laws.weights(y,v,num)
            np.testing.assert_allclose(w,verify_transfer.weights(y,v,num),rtol=1.e-13,atol=1.e-14)
            costs.append(float((w*(ratio-1.-np.log(ratio))).sum()))
        radius=np.ceil(np.sqrt(2*max(costs)))+1
        for h in laws.H:
            k=key+'_'+str(h)
            d=db[k]
            g=d['y']
            wt,name,bench,ok,_=screen.reference(d)
            rmse,mae=np.minimum(controls[k]['L_J'],controls[k]['XP'])[1:]
            lo,hi=limits.tangent(t[ok],g[ok]/base[ok],wt[ok],radius,bench)
            hard=[]
            if 'Q' not in key:
                for i in range(17):
                    ix=ok[:,i]
                    hard.append(limits.tangent(t[ix,i],g[ix,i]/base[ix,i],wt[ix,i]*17,radius,17*name[i])[0])
            group=box(train,(base,query),h)
            size=radius*np.linalg.norm(t,axis=2)
            assert size.min()>np.max(abs(np.log(g[ok]/base[ok])))
            group[2144]=(np.zeros_like(base),np.full_like(base,np.inf))
            for num,(a,z) in group.items():
                target=np.where(ok,g,1.)
                best=np.clip(target,a,z)
                best=np.where(ok,best,1.)
                q=target/best
                l=wt*(q-1.-np.log(q))
                result=bank.score.metrics(g,best)[1]
                assert abs(l.sum()-result['loss'])<1.e-12
                active=(((z>d['V'][3]+1.e-18)|(a<d['V'][3]-1.e-18)).sum(0)>=22).sum()
                gap=l.sum()-bench if num>2144 else lo
                breadth=(l.sum(0)<=name+1.e-11).sum() if num>2144 else (np.array(hard)<=1.e-9).sum()
                err=result['rmse']-rmse
                mad=result['mae']-mae
                tag,block=key.split('_')
                possible=gap<=1.e-9 and err<=1.e-13 and mad<=1.e-13 and active>=9
                for n in ([2144,2145,2146] if num==2144 else [num]):
                    rows.append(dict(num=n,branch=tag,block=block,h=h,qlike_gap=gap,rmse_gap=err,mae_gap=mad,
                                     possible=int(possible),width=breadth if 'Q' not in key else -1,active=active,
                                     radius=radius if n<=2146 else 0))
    df=pd.DataFrame(rows).sort_values(['num','branch','h','block'])
    idx=['num','branch','h']
    q=df.block.str.contains('Q')
    tab=df[~q].set_index(idx).join(df[q].groupby(idx).possible.sum().rename('quarters')).reset_index()
    tab['can']=((tab.possible==1)&(tab.width>=9)&(tab.quarters>=np.where(tab.branch=='full',3,9))).astype(int)
    print(tab.groupby('num').agg(dict(can='sum',width='min',qlike_gap='max',active='min')))
    print(tab[tab.can==0].to_string(index=False))
    assert len(df)==540 and len(tab)==60
    put('limits',df,write)
    put('capacity',tab,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
