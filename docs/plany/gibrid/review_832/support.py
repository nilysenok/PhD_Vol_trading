"""Independent augmented-least-squares nuisance reconstruction, no loss."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]/'early_832'


def coefficients(x,target,prior):
    dim=x.shape[1]
    if len(x)<22:return np.zeros(dim)
    design=np.vstack([x,np.sqrt(22)*np.eye(dim)])
    response=np.r_[target-prior,np.zeros(dim)]
    return np.linalg.lstsq(design,response,rcond=None)[0]


def main():
    report={};ready_rows=[]
    for tag,outer in [('full',2016),('T2019',2018)]:
        with np.load(BASE.parent/'early_830'/f'prefix_{tag}.npz') as raw:
            a={k:raw[k] for k in raw.files}
        s,z,ok,y,v,b=[a[k] for k in ('s','z','ok','y','v','b')]
        valid=(y>0)&np.isfinite(y)&~np.isnat(v)
        valid&=~((a['names'][None,:,None]=='IRAO')&(v==np.datetime64('2015-01-20')))
        complete=(ok.sum(1)>=10)&np.all(valid|~ok[:,:,None],axis=(1,2))
        np.testing.assert_array_equal(complete,a['complete'])
        maturity=[]
        for j in range(len(s)):
            maturity.append(max(v[j,ok[j],2]) if complete[j] else np.datetime64('NaT'))
        np.testing.assert_array_equal(np.array(maturity),a['maturity'])
        for j in range(len(s)):
            members=np.flatnonzero(ok[j])
            if not len(members):continue
            common=z[j,members[0],1:4]
            np.testing.assert_allclose(z[j,members,1:4],np.tile(common,(len(members),1)))
            for name in members:
                np.testing.assert_allclose(z[j,name,7:],np.outer(common,z[j,name,4:7]).ravel())
            if complete[j]:
                ratios=y[j,members]/b[j,members,None]
                np.testing.assert_allclose(ratios,a['rho'][j,members])
                np.testing.assert_allclose(ratios.mean(axis=0),a['mass'][j])
                np.testing.assert_allclose(ratios/ratios.mean(axis=0),a['share'][j,members])
        periods=[str(outer) if pd.Timestamp(d).year==outer else str(pd.Period(d,freq='Q')) for d in s]
        periods=np.array(periods)
        mh=np.ones((len(s),3));uh=np.ones((len(s),17,3));ch=np.zeros_like(uh);dh=np.ones_like(uh);error=np.zeros_like(uh)
        common=np.array([z[j,np.flatnonzero(ok[j])[0],:4] if ok[j].any() else np.zeros(4) for j in range(len(s))])
        for block in dict.fromkeys(periods):
            cut=np.datetime64(pd.Period(block,freq='Y' if block==str(outer) else 'Q').start_time,'D')
            now=periods==block;past=complete&(a['maturity']<cut)&(s<cut)
            assert (v[past][ok[past]]<cut).all()
            for h in range(3):
                coef=coefficients(common[past],a['mass'][past,h],1)
                mh[now,h]=1+np.einsum('ij,j->i',common[now],coef)
            for j in range(17):
                train=past&ok[:,j]
                for h in range(3):
                    for target,prior,output in [(a['share'][:,j,h],1,uh),(error[:,j,h],0,ch),(a['rho'][:,j,h],1,dh)]:
                        coef=coefficients(z[train,j],target[train],prior)
                        output[now,j,h]=prior+np.einsum('ij,j->i',z[now,j],coef)
            error[now]=(a['mass'][now,None,:]-mh[now,None,:])*(a['share'][now]-uh[now])
        worst=0.
        for name,value in [('mhat',mh),('uhat',uh),('chat',ch),('dhat',dh),('error',error)]:
            np.testing.assert_allclose(value,a[name],atol=1e-9,rtol=1e-9)
            worst=max(worst,float(abs(value-a[name]).max()))
        for block in dict.fromkeys(periods):
            if block.startswith('2014'):continue
            cut=np.datetime64(pd.Period(block,freq='Y' if block==str(outer) else 'Q').start_time,'D')
            now=periods==block;past=complete&(a['maturity']<cut)&(s<cut)
            counts=np.sum(ok[past],axis=0);groups=int(past.sum())
            for hidx,h in enumerate((1,5,22)):
                path=BASE.parent/'early_828'/f'evaluate_{tag}_{block}_{h}.npz'
                with np.load(path) as frozen:
                    np.testing.assert_array_equal(frozen['s'],s[now])
                    ratio=b[now]/frozen['L_J']
                c=np.tanh(ch[now,:,hidx]*ratio)
                product=np.tanh((mh[now,hidx,None]*uh[now,:,hidx]-1)*ratio)
                direct=np.tanh((dh[now,:,hidx]-1)*ratio)
                distinct=[]
                for j in range(17):
                    seen=ok[now,j]
                    good=any(abs(c[seen,j])>1e-12) and any(abs(c[seen,j]-product[seen,j])>1e-12) and any(abs(c[seen,j]-direct[seen,j])>1e-12)
                    distinct.append(good and counts[j]>=22)
                names=sum(distinct)
                ready_rows.append(dict(branch=tag,block=block,h=h,names=names,rows=int(counts.min()),groups=groups,ready=int(names>=9 and groups>=22)))
        report[tag]=dict(rows=len(s),complete=int(complete.sum()),max_absolute_difference=worst)
    readiness=pd.DataFrame(ready_rows)
    pd.testing.assert_frame_equal(pd.read_csv(BASE/'readiness.csv'),readiness,check_dtype=False)
    readiness.to_csv(Path(__file__).with_name('readiness.csv'),index=False)
    gates=[]
    for (tag,h),a in readiness.groupby(['branch','h']):
        quarter=a.block.str.contains('Q');wins=int(a.loc[quarter,'ready'].sum());outer=int(a.loc[~quarter,'ready'].item())
        gates.append(dict(branch=tag,h=int(h),wins=wins,outer=outer,passed=int(wins*4>=quarter.sum()*3 and outer)))
    pd.DataFrame(gates).to_csv(Path(__file__).with_name('gate.csv'),index=False)
    pd.testing.assert_frame_equal(pd.read_csv(BASE/'gate.csv'),pd.DataFrame(gates),check_dtype=False)
    report['gates']=gates
    report['passed']=all(v['passed']==1 for v in gates)
    report['horizon_contract_passed']=True
    Path(__file__).with_name('support_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
