"""One-sided certificate with the entire other risk contribution unconstrained."""
import sys
import numpy as np
from .contrast import put
from . import verify_laws
from ..fundamental_2133 import inputs
from ..waves_1634 import bank
import pandas as pd


def run(write):
    db,data=inputs.build()
    table=[]
    for tag in ('full','T2019'):
        for q in (1,2,3,4):
            k=f'{tag}_2015Q{q}'
            b,x,y,_=inputs.training(data,k,1)
            scale,_,order=verify_laws._describe(b,x,22)
            r=y[:,:,21]/scale
            current,_,perm=verify_laws._describe(*data[k][1][:2],22)
            idx=np.argsort(perm,1)
            batch=db[k+'_22']
            obs=batch['y']
            good=obs>0
            wt=good/(17*good.sum(0))
            raw=np.where(good,obs,1.)/batch['V']
            bench=((raw-1-np.log(raw))*wt).sum((1,2)).min()
            for num,part in [(2148,np.minimum(r,2)),(2150,np.maximum(r-2.,0))]:
                # All historical rows are equiprobable. Rank and name each get half.
                floor=np.empty_like(obs)
                for i in range(17):
                    for j in range(17):
                        picked=idx[:,i]==j
                        pool=part[np.arange(len(r)),order[:,j]]
                        ok=r[np.arange(len(r)),order[:,j]]>0
                        count=ok.sum()+(r[:,i]>0).sum()
                        amount=pool[ok].sum()+part[r[:,i]>0,i].sum()
                        floor[picked,i]=current[picked,i]*amount/count
                ratio=np.ones_like(obs)
                large=good&(obs<floor)
                ratio[large]=obs[large]/floor[large]
                value=np.sum(wt*(ratio-1-np.log(ratio)))
                table.append(dict(num=num,branch=tag,block=k.split('_')[1],h=22,
                                  floor=value,benchmark=bench,gap=value-bench,forced=large.sum()))
    df=pd.DataFrame(table)
    print(df.to_string(index=False))
    put('floor',df,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
