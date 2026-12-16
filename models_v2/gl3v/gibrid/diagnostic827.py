"""K830: training-only ray optimum of the frozen Q824 direction."""
from pathlib import Path
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .queue824 import fit

OUT=ROOT/'deep_827'


def objective(t,groups,norm):
    loss=11*t*t*norm;grad=22*t*norm
    for a,r in groups:
        logw=np.log(r)-t*a;high=logw.max()
        weights=np.exp(logw-high);weights/=weights.sum()
        loss+=len(a)*(high+np.log(np.exp(logw-high).sum())-np.log(r.sum()))+t*a.sum()
        grad+=a.sum()-len(a)*(weights*a).sum()
    return loss,grad


def run():
    history=pd.read_csv(ROOT/'early_824/history.csv')
    prev=pd.read_csv(ROOT/'early_821/history.csv')
    train=pd.read_csv(ROOT/'early_824/train.csv')
    support=pd.read_csv(ROOT/'early_824/support.csv')
    rows=[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        data=np.load(ROOT/f'deep_826/input_{tag}.npz');i=data['i'];x=data['x'];v=data['v'];rho=data['rho']
        for z,h in enumerate((1,5,22)):
            def select(a):return a[(a.branch==tag)&(a.block.astype(str)==str(yr))&(a.h==h)]
            active=select(prev).sort_values('ticker').active.to_numpy(bool)
            active&=bool(select(support).active.item())
            beta=select(history).sort_values('ticker')[['QK','QG','QE']].to_numpy()
            calc=fit(x,i,rho[:,z],v[:,z],active)
            np.testing.assert_allclose(calc[1],beta,atol=1e-11,rtol=1e-11)
            groups=[];all_a=[];all_r=[];group_id=[]
            for k,day in enumerate(np.unique(v[:,z])):
                g=(v[:,z]==day)&active[i]
                if g.sum()<10:continue
                a=(x[g]*beta[i[g]]).sum(1);r=rho[g,z]
                groups.append((a,r));all_a.extend(a);all_r.extend(r);group_id.extend([k]*len(a))
            norm=float((beta*beta).sum());maximum=float(abs(beta).sum(1).max())
            tmax=.5/maximum if maximum>1e-15 else 0.
            lo=0.;hi=tmax
            if objective(lo,groups,norm)[1]>=0:hi=0.
            elif objective(hi,groups,norm)[1]<=0:lo=hi
            else:
                for _ in range(80):
                    mid=(lo+hi)/2
                    if objective(mid,groups,norm)[1]<0:lo=mid
                    else:hi=mid
            optimum=(lo+hi)/2
            one=objective(1.,groups,norm)[0];best,derivative=objective(optimum,groups,norm)
            target=select(train);target=target[target.rule=='Q'].delta.item()
            np.testing.assert_allclose(one,target,atol=1e-10,rtol=1e-10)
            assert best<=one+1e-10
            with (OUT/f'input_{tag}_{h}.npz').open('xb') as f:
                np.savez_compressed(f,a=all_a,rho=all_r,group=group_id,norm=norm,tmax=tmax)
            rows.append(dict(branch=tag,h=h,tmax=tmax,t=optimum,one=one,best=best,
                             derivative=derivative,remaining=one-best,
                             omitted=(one-best)/(-best) if best<0 else 0.))
    pd.DataFrame(rows).to_csv(OUT/'ray.csv',index=False)


if __name__=='__main__':run()
