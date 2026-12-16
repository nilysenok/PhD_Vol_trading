"""Independent h-key contract audit. No full/2019/OOS inputs."""
from pathlib import Path
import json
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
H=(1,5,22)


def substitution():
    from models_v2.gl3v.gibrid import train832 as t
    dates=np.array(['2015-01-05','2015-01-06'],dtype='datetime64[D]')
    baseline=np.full((2,17),7.)
    calls=[]
    def load(path,*args,**kwargs):
        name=Path(path).name;calls.append(name)
        if name.startswith('prefix_'):return dict(s=dates,b=baseline)
        horizon=int(Path(name).stem.split('_')[-1])
        assert horizon in H
        return dict(s=dates,L_J=np.full((2,17),{1:2.,5:3.,22:5.}[horizon]))
    with patch.object(t.np,'load',load):
        data,f,blocks,ratio=t.inputs('full',2016)
    assert f.shape==(2,17,3),('missing_h_axis',f.shape)
    np.testing.assert_array_equal(f,np.broadcast_to(np.array([2.,3.,5.]),f.shape))
    np.testing.assert_array_equal(ratio,baseline[:,:,None]/f)
    assert len(set(calls))==4,calls
    synthetic=dict(b=baseline,z=np.zeros((2,17,2)),mhat=np.full((2,3),2.),
                   uhat=np.ones((2,17,3)),chat=np.full((2,17,3),.25),
                   dhat=np.full((2,17,3),1.5))
    for z in range(3):
        got=t.features(synthetic,ratio,z)
        np.testing.assert_array_equal(got['C832'][:,:,-2],np.tanh(ratio[:,:,z]))
        np.testing.assert_array_equal(got['C832'][:,:,-1],np.tanh(.25*ratio[:,:,z]))
        np.testing.assert_array_equal(got['D832'][:,:,-2],np.tanh(.5*ratio[:,:,z]))
    return dict(shape=list(f.shape),sentinel=[2,3,5],calls=calls,features_three_h_passed=True)


def audit831():
    paths=sorted((ROOT/'early_831').glob('*.npz'));assert len(paths)==54
    cache={}
    def ref(tag,block,h):
        key=(tag,block,h)
        if key not in cache:
            with np.load(ROOT/'early_828'/f'evaluate_{tag}_{block}_{h}.npz',allow_pickle=False) as d:
                cache[key]={k:d[k] for k in ['s','names','B','L_J','y']}
        return cache[key]
    count=0
    for path in paths:
        tag,block,hs=path.stem.split('_');h=int(hs);z=H.index(h)
        source=ref(tag,block,h)
        with np.load(path,allow_pickle=False) as a:
            np.testing.assert_array_equal(a['names'],source['names'])
            np.testing.assert_array_equal(a['query_s'],source['s'])
            np.testing.assert_array_equal(a['query_B'],source['B'])
            np.testing.assert_array_equal(a['query_LJ'],source['L_J'])
            s=a['train_s'];i=a['train_i'];v=a['train_v']
            assert v.shape==(len(s),3)
            if len(s):
                assert np.all((s<v[:,0])&(v[:,0]<v[:,1])&(v[:,1]<v[:,2]))
                labels=np.empty(len(s));b=np.empty(len(s));lj=np.empty(len(s))
                for day in np.unique(s):
                    period=str(__import__('pandas').Period(day,freq='Q'))
                    old=ref(tag,period,h)
                    q=np.flatnonzero(old['s']==day);assert len(q)==1
                    rows=s==day;at=q.item();idx=i[rows]
                    labels[rows]=old['y'][at,idx]
                    b[rows]=old['B'][at,idx];lj[rows]=old['L_J'][at,idx]
                np.testing.assert_array_equal(a['train_B'],b)
                np.testing.assert_array_equal(a['train_LJ'],lj)
                np.testing.assert_allclose(a['train_r'],labels/b,rtol=0,atol=1e-12)
                count+=len(s)
    return dict(files=len(paths),training_rows=count,keys='branch,block,h',passed=True)


def real832():
    from models_v2.gl3v.gibrid.train832 import inputs
    checked=0
    for tag,yr in [('full',2016),('T2019',2018)]:
        data,f,blocks,ratio=inputs(tag,yr)
        for block in np.unique(blocks):
            at=blocks==block
            if block.startswith('2014'):
                np.testing.assert_array_equal(f[at],np.repeat(data['b'][at,:,None],3,axis=2))
                continue
            for z,h in enumerate(H):
                with np.load(ROOT/'early_828'/f'evaluate_{tag}_{block}_{h}.npz') as old:
                    np.testing.assert_array_equal(data['s'][at],old['s'])
                    np.testing.assert_array_equal(data['names'],old['names'])
                    np.testing.assert_array_equal(f[at,:,z],old['L_J'])
                    # Quarter exports deliberately suppress targets beyond block end.
                    import pandas as pd
                    end=np.datetime64(pd.Period(block,freq='Y' if block==str(yr) else 'Q').end_time,'D')
                    actual=data['y'][at,:,z];target=data['v'][at,:,z]
                    common=np.isfinite(old['y'])
                    np.testing.assert_array_equal(actual[common],old['y'][common])
                    extra=np.isfinite(actual)&~common
                    assert np.all(target[extra]>end),('unexpected_label_disagreement',tag,block,h)
                np.testing.assert_array_equal(ratio[at,:,z],data['b'][at]/f[at,:,z])
                checked+=1
    return dict(joined_blocks_h=checked,passed=True)


def exports832():
    from models_v2.gl3v.gibrid import train832 as t
    paths=sorted((ROOT/'early_832'/'training').glob('*.npz'))
    assert len(paths)==270,('incomplete_training',len(paths))
    inputs={tag:t.inputs(tag,yr) for tag,yr in [('full',2016),('T2019',2018)]}
    for path in paths:
        tag,block,h,rule=path.stem.split('_');h=int(h);z=H.index(h)
        data,f,blocks,ratio=inputs[tag]
        with np.load(path) as a:
            ds=data['s'].searchsorted(a['s']);i=a['i']
            np.testing.assert_array_equal(data['s'][ds],a['s'])
            assert a['horizon'].item()==h
            np.testing.assert_array_equal(a['origin_block'],blocks[ds])
            np.testing.assert_array_equal(a['anchor'],f[ds,i,z])
            np.testing.assert_array_equal(a['y'],data['y'][ds,i,z])
            np.testing.assert_array_equal(a['r'],data['y'][ds,i,z]/f[ds,i,z])
            np.testing.assert_array_equal(a['v'],data['v'][ds,i])
            assert (a['v']<a['cut']).all()
            expected=t.features(data,ratio,z)[rule][ds,i]
            np.testing.assert_array_equal(a['x'],expected)
    releases=sorted((ROOT/'early_832').glob('issue_*.npz'))
    assert len(releases)==54,('incomplete_release',len(releases))
    for path in releases:
        _,tag,block,hs=path.stem.split('_');h=int(hs)
        with np.load(path) as a,np.load(ROOT/'early_828'/f'evaluate_{tag}_{block}_{h}.npz') as old:
            np.testing.assert_array_equal(a['s'],old['s'])
            np.testing.assert_array_equal(a['names'],old['names'])
            np.testing.assert_array_equal(a['f'],old['L_J'])
            np.testing.assert_array_equal(a['y'],old['y'])
            for rule in t.RULES:
                x=a[rule+'_x'];beta=a[rule+'_beta']
                shift=np.where(a['ok'],np.sum(x*beta[None],axis=2),0.)
                np.testing.assert_allclose(a[rule],old['L_J']*np.exp(shift),rtol=1e-11,atol=1e-11)
    return dict(training=len(paths),release=len(releases),passed=True)


def main():
    out=dict(substitution=substitution(),path831=audit831(),path832=real832())
    if '--exports' in __import__('sys').argv:out['exports832']=exports832()
    Path(__file__).with_name('validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))

if __name__=='__main__':main()
