"""Independently recover every signed 22-RV path from verified S01."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.screen591 import source

BASE=Path(__file__).resolve().parents[1]


def build(frame,origins,names):
    values=np.zeros((len(origins),17,22));reason=np.zeros((len(origins),17),np.int8);baselines=np.zeros((len(origins),17))
    for j,name in enumerate(names):
        own=frame.loc[frame.ticker==name].set_index('date').sort_index()
        dates=own.index.to_numpy(dtype='datetime64[D]');rv=own.rv.to_numpy()
        end=np.searchsorted(dates,origins,side='left')
        positions=np.maximum(end[:,None]+np.arange(-22,0),0)
        path=rv[positions];days=dates[positions]
        status=np.where(np.any(days==np.datetime64('2015-01-20'),axis=1)&(name=='IRAO'),4,0)
        status=np.where(np.any(path<=0,axis=1),3,status)
        status=np.where(np.any(~np.isfinite(path),axis=1),2,status)
        status=np.where(end<22,1,status)
        reason[:,j]=status
        good=status==0
        assert (days[good]<origins[good,None]).all()
        values[good,j]=np.sqrt(22)*path[good]/np.sum(path[good],axis=1,keepdims=True)
        for k,last in enumerate(end):
            available=np.isfinite(rv[:last])&(rv[:last]>0)
            if name=='IRAO':available&=dates[:last]!=np.datetime64('2015-01-20')
            baselines[k,j]=np.mean(path[k]) if good[k] else np.mean(rv[:last][available])
    return values,reason,baselines


def main():
    checked=0;bad=set()
    for tag,yr in [('full',2016),('T2019',2018)]:
        paths=sorted((BASE/'early_835').glob(f'{tag}_*.npz'))
        all_dates=[]
        for path in paths:
            with np.load(path) as a:all_dates.extend([a['train_s'],a['query_s']])
        axis=np.unique(np.concatenate(all_dates));frame=source(f'{yr}-12-31')
        names=np.array(sorted(frame.ticker.unique()))
        values,reasons,baselines=build(frame,axis,names)
        for path in paths:
            h=int(path.stem.split('_')[-1]);z=(1,5,22).index(h)
            with np.load(path) as a:
                assert str(a['source_831_sha256'])==sha256((BASE/'early_831'/path.name).read_bytes()).hexdigest()
                np.testing.assert_array_equal(a['names'],names)
                qs=np.searchsorted(axis,a['query_s']);ts=np.searchsorted(axis,a['train_s']);ii=a['train_i']
                np.testing.assert_allclose(a['query_a'],values[qs],atol=1e-14,rtol=1e-14)
                np.testing.assert_allclose(a['train_a'],values[ts,ii],atol=1e-14,rtol=1e-14)
                np.testing.assert_array_equal(a['query_pathreason'],reasons[qs])
                np.testing.assert_array_equal(a['train_pathreason'],reasons[ts,ii])
                np.testing.assert_array_equal(a['train_pathvalid'],reasons[ts,ii]==0)
                np.testing.assert_allclose(a['train_B'],baselines[ts,ii],atol=1e-14,rtol=1e-12)
                np.testing.assert_allclose(a['query_B'],baselines[qs],atol=1e-14,rtol=1e-12)
                for d,j,c in zip(a['train_s'][~a['train_pathvalid']],ii[~a['train_pathvalid']],a['train_pathreason'][~a['train_pathvalid']]):
                    bad.add((str(d),str(names[j]),int(c)))
                with np.load(BASE/'early_828'/f'{path.stem}_Q.npz') as old:
                    np.testing.assert_array_equal(old['i'],ii)
                    np.testing.assert_array_equal(old['v'],a['train_v'][:,z])
                    np.testing.assert_allclose(old['r'],a['train_r'],atol=1e-14,rtol=1e-14)
                    np.testing.assert_allclose(a['train_r_source_Y_over_B']*a['train_B']/a['train_LJ'],a['train_r'],atol=1e-14,rtol=1e-14)
                    assert str(a['target_anchor'])==f'L_J_h{h}'
                    np.testing.assert_array_equal(a['train_z'],old['x'])
                checked+=1
    result=dict(files=checked,missing_paths=sorted(bad),passed=True)
    Path(__file__).with_name('input_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
