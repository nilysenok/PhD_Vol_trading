"""Synthetic own-LJ contracts; no market data, cached forecasts or metrics."""
from io import BytesIO
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.special


def main():
    def forbidden(*args,**kwargs):raise AssertionError('historical I/O during pure import')
    with patch.object(pd,'read_parquet',forbidden),patch.object(pd,'read_csv',forbidden), \
         patch.object(np,'load',forbidden),patch.object(Path,'read_bytes',forbidden), \
         patch.object(Path,'read_text',forbidden):
        from . import own_lj_core as core
    for name in ('screen591','bv558','cache621','screen835','screen819'):
        assert __package__+'.'+name not in sys.modules,'eager historical module '+name
    from . import own_lj_dev as cli
    with patch.object(cli,'preflight',side_effect=ValueError('sentinel gate')):
        try:cli.run(False)
        except ValueError as exc:assert str(exc)=='sentinel gate'
        else:raise AssertionError('source import bypassed gate')
    rng=np.random.default_rng(591816819)
    days=pd.bdate_range('2014-06-02',periods=210)
    names=[f'N{i:02}' for i in range(16)]+['IRAO']
    names.sort()
    rows=[]
    for i,name in enumerate(names):
        for k,day in enumerate(days):
            value=.001*np.exp(.02*i+.15*np.sin(k/9)+rng.normal(0,.1))
            rows.append(dict(ticker=name,date=day,rv=value,jump=value*.1))
    frame=pd.DataFrame(rows).sort_values(['ticker','date']).reset_index(drop=True)
    cut=days[100].to_datetime64().astype('datetime64[D]')
    s=days[110:113].to_numpy('datetime64[D]')
    b=core.p.query(frame,s,names)['B']
    path=core.state.trajectory(frame,names,cut)
    xp=core.xp_kernel.features(path,s)[1]
    hist=core.grid.history(frame,names,s)
    z19,codes=core.contrast.build(frame,names,s,hist[-1].sum(-1)>=9)
    transforms=[core.level.transform(hist,b,xp[:,:,k]) for k in range(3)]
    core.prefix_check(frame,names,s,cut,b,xp,[z for z,_ in transforms],
                      [m for _,m in transforms],z19,codes)
    assert xp.shape==(3,17,3) and np.isfinite(xp).all() and (xp>0).all()
    for k,h in enumerate(core.H):
        z16,ok16=transforms[k]
        issued=core.level.apply(None,np.zeros(17,int),z16,ok16,b,xp[:,:,k],names)
        np.testing.assert_array_equal(issued[0]['T0'],xp[:,:,k])
        issued19=core.contrast.apply(None,np.zeros(17,int),z19,codes[:,:,30]==1,
                                    issued[0]['T0'],names)
        np.testing.assert_array_equal(issued19[0]['L_J'],xp[:,:,k])
        y,v=core.p.labels(frame,s,names,h)
        assert (v>s[:,None]).all()
        for j,name in enumerate(names):
            g=frame[frame.ticker==name]
            axis=g.date.to_numpy('datetime64[D]');ix=axis.searchsorted(s)
            np.testing.assert_array_equal(v[:,j],axis[ix+h])
            np.testing.assert_array_equal(y[:,j],g.rv.to_numpy()[ix+h])
    defect_s=np.array(['2015-01-21'],dtype='datetime64[D]')
    defect=core.grid.history(frame,names,defect_s)
    assert not defect[2][0,names.index('IRAO')]
    assert defect[2][0,np.arange(17)!=names.index('IRAO')].all()
    # Exercise the actual cold replay's horizon slicing with distinct anchors.
    def anchors(history,axis):
        x=np.broadcast_to(np.array([2.,3.,5.]),(len(axis),17,3)).copy()
        return np.zeros((len(axis),17),bool),x
    with patch.object(core.xp_kernel,'features',side_effect=anchors):
        stream=core.replay(frame,'full',2016)
        for h,anchor in zip(core.H,(2.,3.,5.)):
            _,arrays=next(stream)
            assert arrays['h']==h
            for key in ('XP','T0','L_J'):
                np.testing.assert_array_equal(arrays[key],np.full(arrays[key].shape,anchor))
        stream.close()
    meta={}
    core.merged_den([(np.array([[2.,3.,5.,7.]]),np.array(['2015Q1']))],'bank16',meta)
    np.testing.assert_array_equal(meta['bank16_denominator'],np.array([[2.,3.,5.,7.]]))
    assert meta['bank16_sourceblock'][0]=='2015Q1'
    core.merged_den([],'bank19',meta)
    assert meta['bank19_denominator'].shape==(0,1)
    assert (core.state592.fit([np.ones(100) for _ in names])[1]==0).all()
    empty=np.empty((0,3))
    for cut2 in (np.datetime64('2015-01-02'),np.datetime64('2015-01-03')):
        history=[(np.array(['2015-01-01'],dtype='datetime64[D]'),
                  np.array(['2015-01-02'],dtype='datetime64[D]'),
                  np.array([0]),empty,np.array([1.]))]
        if cut2==np.datetime64('2015-01-02'):
            try:core.trainer.support(history,cut2)
            except ValueError:pass
            else:raise AssertionError('maturity equality accepted')
        else:assert core.trainer.support(history,cut2)['n']==1
    bad=np.flatnonzero(hist[0].astype('datetime64[D]')==np.datetime64('2015-01-20'))
    assert len(bad)==0  # Synthetic query precedes the known defect.
    try:core.blocks(2019)
    except ValueError:pass
    else:raise AssertionError('final endpoint accepted')
    try:next(core.replay(None,'T2019',2019))
    except ValueError:pass
    else:raise AssertionError('branch endpoint mismatch accepted')
    from .own_lj_io import packet
    arrays=dict(a=np.arange(12.).reshape(3,4),d=np.array(cut),s=np.array('full'))
    raw=packet(arrays)
    assert raw==packet(arrays)
    with np.load(BytesIO(raw),allow_pickle=False) as archive:
        for key,value in arrays.items():np.testing.assert_array_equal(archive[key],value)
    print('PASS own-LJ synthetic: pure imports, gate-first, physical prefixes,')
    print('  B/XP/T0/LJ cold, h/session targets, strict maturity, dev scope, deterministic export')


if __name__=='__main__':main()
