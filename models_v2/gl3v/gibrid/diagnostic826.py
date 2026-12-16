"""K829: retrospective fixed-coordinate epoch gradients, no forecasts."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from . import screen824 as screen
from .screen820 import recover
from .screen823 import frozen
from . import queue821 as old

OUT=Path('docs/plany/gibrid/deep_826')


def measure(s,v,i,x,rho,names,tag):
    epoch=pd.PeriodIndex(v[:,2],freq='Q')
    keep=s>=epoch.start_time.to_numpy(dtype='datetime64[D]')
    assert (v[:,2]<np.datetime64('2016-01-01' if tag=='full' else '2018-01-01')).all()
    records=[]; comparisons=[]
    for h,k in enumerate((1,5,22)):
        previous={}; cumulative={}
        for ep in sorted(epoch.unique()):
            at=np.flatnonzero(keep&(epoch==ep))
            contribution=np.zeros((len(at),3));valid=np.zeros(len(at),bool)
            for day in np.unique(v[at,h]):
                g=np.flatnonzero(v[at,h]==day)
                if len(g)<10:continue
                assert len(np.unique(i[at[g]]))==len(g)
                z=x[at[g]]-x[at[g]].mean(0)
                q=rho[at[g],h]/rho[at[g],h].mean()-1
                contribution[g]=z*q[:,None];valid[g]=True
            for j,name in enumerate(names):
                use=valid&(i[at]==j);vec=contribution[use].sum(0);count=int(use.sum())
                records.append(dict(branch=tag,h=k,epoch=str(ep),ticker=name,n=count,
                                    **dict(zip('KGE',vec))))
                for label,memory in [('adjacent',previous),('cumulative',cumulative)]:
                    if j not in memory:continue
                    ref,n=memory[j];norm=np.linalg.norm(ref)*np.linalg.norm(vec)
                    dot=float(ref@vec);projections=contribution[use]@ref
                    # One record per name/date, hence deletion is a date deletion.
                    robust=dot-max(0.,projections.max(initial=0.))
                    comparisons.append(dict(branch=tag,h=k,epoch=str(ep),ticker=name,mode=label,
                        n=count,past_n=n,dot=dot,cosine=dot/norm if norm>1e-12 else 0.,
                        robust=robust,eligible=int(count>=22 and n>=22 and norm>1e-12),
                        aligned=int(dot>0),stable=int(robust>0)))
                previous[j]=(vec,count)
                ref,n=cumulative.get(j,(np.zeros(3),0));cumulative[j]=(ref+vec,n+count)
    return pd.DataFrame(records),pd.DataFrame(comparisons)


def main():
    OUT.mkdir(exist_ok=True)
    book,refs=recover()
    previous=frozen('support.csv','287953b4bcc4044e0aa672e4e168049cd8b803d2cb0dd0f85b9a4cbe65603f63')
    history=frozen('history.csv','233c01373a095bcf65313f059fce87bc03bd20c97bacabd41ad3defe6b4d03ad',['ticker'])
    real=old.observations;captured={}
    def capture(past,cut,x,ok):
        answer=real(past,cut,x,ok)
        if str(cut) in ('2016-01-01','2018-01-01'):
            captured[str(cut)]=answer[-1]
        return answer
    old.observations=capture
    tables=[];cmp=[]
    try:
        for tag,yr in screen.cache621.ENDS.items():
            out=dict(support=[],history=[],train=[])
            screen.branch(tag,yr,book,refs,out,previous,history)
            s,v,i,x,rho=captured[f'{yr}-01-01']
            names=sorted(screen.inputs(tag,yr)[1])
            path=OUT/f'input_{tag}.npz'
            with path.open('xb') as f:np.savez_compressed(f,s=s,v=v,i=i,x=x,rho=rho,names=names)
            print(path,sha256(path.read_bytes()).hexdigest(),flush=True)
            a,b=measure(s,v,i,x,rho,names,tag);tables.append(a);cmp.append(b)
    finally:old.observations=real
    for name,parts in [('epochs',tables),('comparisons',cmp)]:
        pd.concat(parts,ignore_index=True).to_csv(OUT/f'{name}.csv',index=False)


if __name__=='__main__':main()
