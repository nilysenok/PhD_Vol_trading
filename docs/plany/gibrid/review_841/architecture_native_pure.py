"""Poisoned-future/forbidden-label fixtures for841 native reconstruction."""
from unittest.mock import patch
import numpy as np
import pandas as pd
from . import architecture_native as ref
from models_v2.gl3v.gibrid import queue820,queue821,pair591


def forbidden(*args,**kwargs):raise AssertionError('SUPERVISED_OR_TARGET_FUNCTION_CALLED')


def main():
    names=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
    days=pd.date_range('2014-01-01','2015-06-01');t=np.arange(len(days))
    frame=pd.concat([pd.DataFrame(dict(ticker=name,date=days,
        rv=1.+i/10.+.1*np.sin(t*(.03+.0001*i))+.2*np.cos(t*.05+i*.13),jump=0.))
        for i,name in enumerate(names)],ignore_index=True)
    axis=np.array(['2015-04-01','2015-04-03','2015-04-07'],dtype='datetime64[D]')
    with patch.object(queue820,'prepare',side_effect=forbidden),patch.object(queue821,'observations',side_effect=forbidden),\
         patch.object(queue821,'train',side_effect=forbidden),patch.object(pair591,'labels',side_effect=forbidden):
        bulk,codes=ref.raw_features(frame,names,axis)
        for pos,s in enumerate(axis):
            prefix=frame[frame.date<pd.Timestamp(s)]
            one,c=ref.raw_features(prefix,names,axis[[pos]])
            np.testing.assert_array_equal(c,codes[[pos]])
            np.testing.assert_allclose(one,bulk[[pos]],rtol=0.,atol=1e-12)
            poison=frame.copy();poison.loc[poison.date>=pd.Timestamp(s),'rv']=99999.
            poisoned,cp=ref.raw_features(poison,names,axis[[pos]])
            np.testing.assert_array_equal(cp,c)
            np.testing.assert_allclose(poisoned,one,rtol=0.,atol=1e-12)
        # Supplied invented mature native raw rows; no truth response exists.
        n=27;idx=np.repeat(np.arange(17),n);ss=np.tile(np.arange(n),17)
        origin=np.datetime64('2015-01-01')+ss.astype('timedelta64[D]')
        v=origin[:,None]+np.array([1,5,22]).astype('timedelta64[D]')
        raw=np.column_stack([np.sin(ss*(.1+j*.003)+idx*.1)+np.cos(idx*.03+j*.17) for j in range(25)])
        active=np.arange(17)<9;valid=codes[:,:,30]==1
        a,z,ok=ref.replay(origin,v,idx,raw,bulk,valid,active,np.datetime64('2015-04-01'))
        assert a.shape==(459,3) and z.shape==(3,17,3)
        np.testing.assert_array_equal(ok,valid&active)
    print('PASS841 canonicalnative targetfree: no prepare/train/labels, prefix/futurepoison/oldactive; actual0')


if __name__=='__main__':main()
