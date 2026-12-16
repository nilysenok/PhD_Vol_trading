"""Independent K834 signed-input forecast/support reconstruction, without y."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from independent import query,ess

BASE=Path(__file__).resolve().parents[1]/'early_835'


def main():
    paths=sorted(BASE.glob('*.npz'));assert len(paths)==54,len(paths)
    count=0;worst=0.;rows=[]
    for path in paths:
        tag,block,h=path.stem.split('_');h=int(h);z=(1,5,22).index(h)
        cut=np.datetime64(pd.Period(block,freq='Q' if 'Q' in block else 'Y').start_time,'D')
        with np.load(path) as a:
            assert (a['train_v'][:,2]<cut).all()
            forecast=np.broadcast_to(a['query_LJ'],a['forecasts'].shape).copy()
            computed=np.zeros_like(a['stats'])
            with np.load(BASE.parent/'early_831'/path.name) as origin:
                np.testing.assert_array_equal(a['stats'][:,:,:8],origin['stats'][:,:,:8])
            for j in range(17):
                original=a['train_i']==j
                take=original&a['train_pathvalid']
                train_a,train_z,ratio,dates=[a[k][take] for k in ('train_a','train_z','train_r','train_v')]
                dates=dates[:,z]
                assert len(np.unique(a['train_s'][take]))==take.sum()
                assert len(np.unique(dates))==take.sum()
                if not take.any():
                    rows.append(dict(branch=tag,block=block,h=h,ticker=str(a['names'][j]),rows=0,target_dates=0,supported=0,different_CF=0,different_FS=0,active=0,
                        original_rows=int(original.sum()),unavailable_paths=int((original&~a['train_pathvalid']).sum())))
                    continue
                np.testing.assert_allclose(train_a.sum(axis=1),np.sqrt(22),atol=1e-12)
                assert (train_a>0).all()
                for d in range(len(a['query_s'])):
                    result,w,t,match=query(a['query_a'][d,j],a['query_z'][d,j],train_a,train_z,
                        ratio,dates,a['query_B'][d,j],a['query_LJ'][d,j])
                    scores=[ess(w[k]) if k in w else 0. for k in 'CFSM']
                    ready=bool(a['query_valid'][d,j] and len(dates)>=22 and min(scores)>=22-1e-10 and match)
                    computed[d,j]=[*scores,t,sum(w['F']),len(dates),int(ready),0]
                    if ready:
                        for k,rule in enumerate('CFSM'):
                            forecast[k,d,j]=result[rule]
                            mu=(22+sum(w[rule]*ratio))/(22+sum(w[rule]))
                            computed[d,j,8]+=abs(np.log(mu))>.5
                n=int(computed[:,j,7].sum())
                f=forecast[:, :, j]
                cf=int(np.sum(abs(np.log(f[1]/f[0]))>1e-12));fs=int(np.sum(abs(np.log(f[1]/f[2]))>1e-12))
                rows.append(dict(branch=tag,block=block,h=h,ticker=str(a['names'][j]),rows=int(take.sum()),target_dates=len(np.unique(dates)),supported=n,different_CF=cf,different_FS=fs,active=int(n>=22 and cf>=22 and fs>=22),
                                 original_rows=int(original.sum()),unavailable_paths=int((original&~a['train_pathvalid']).sum())))
            difference=abs(forecast-a['forecasts']);relative=difference/a['forecasts']
            assert difference.max()<=1e-11 and relative.max()<=1e-11,(path.name,relative.max())
            np.testing.assert_array_equal(computed[:,:,6:],a['stats'][:,:,6:])
            np.testing.assert_allclose(computed[:,:,:6],a['stats'][:,:,:6],atol=1e-8,rtol=1e-9)
            count+=forecast.size;worst=max(worst,float(relative.max()))
        print(path.name,flush=True)
    personal=pd.DataFrame(rows).sort_values(['branch','block','h','ticker']).reset_index(drop=True)
    primary=pd.read_csv(BASE/'personal.csv').sort_values(['branch','block','h','ticker']).reset_index(drop=True)
    pd.testing.assert_frame_equal(personal[primary.columns],primary,check_dtype=False)
    personal.to_csv(Path(__file__).with_name('personal.csv'),index=False)
    support=personal.groupby(['branch','block','h']).active.sum().reset_index(name='active_names')
    support['active']=(support.active_names>=9).astype(int)
    gates=[]
    for (tag,h),a in support.groupby(['branch','h']):
        q=a.block.str.contains('Q');wins=int(a.loc[q,'active'].sum());outer=int(a.loc[~q,'active'].item())
        gates.append(dict(branch=tag,h=int(h),quarters=wins,total_quarters=int(q.sum()),outer=outer,passed=int(wins*4>=q.sum()*3 and outer)))
    independent_gate=pd.DataFrame(gates)
    reference=pd.read_csv(BASE/'gate.csv')
    pd.testing.assert_frame_equal(independent_gate[reference.columns],reference,check_dtype=False)
    independent_gate.to_csv(Path(__file__).with_name('gate.csv'),index=False)
    Path(__file__).with_name('validation.json').write_text(json.dumps(dict(files=len(paths),forecast_values=count,max_relative_error=worst,passed=True),indent=2)+'\n')


if __name__=='__main__':main()
