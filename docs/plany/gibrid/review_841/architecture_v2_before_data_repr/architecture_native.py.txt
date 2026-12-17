"""Target-free canonical native3KGE replay from supplied raw features only."""
import numpy as np


def raw_features(frame,names,axis):
    # These are frozen unsupervised lineage primitives, not new predictors.
    from models_v2.gl3v.gibrid import queue815,queue820
    names=list(names)
    readiness=queue815.history(frame,names,axis)[-1].sum(-1)>=9
    return queue820.build(frame,names,axis,readiness)


def replay(train_s,train_v,index,train_raw,query_raw,query_raw_valid,old_active,cut):
    from models_v2.gl3v.gibrid.queue821 import design
    assert old_active.dtype==bool and old_active.shape==(17,)
    assert train_raw.shape[0]==len(index)==len(train_s)==len(train_v)
    assert (train_s<train_v[:,0]).all() and (train_v[:,0]<train_v[:,1]).all()
    assert (train_v[:,1]<train_v[:,2]).all() and (train_v[:,2]<cut).all()
    assert len(set(zip(train_s.astype(str),index.tolist())))==len(index)
    fit=np.zeros((len(index),3));current=np.zeros(query_raw.shape[:2]+(3,))
    for i in range(17):
        rows=np.flatnonzero(index==i)
        if len(rows)>=22:
            fit[rows],current[:,i]=design(np.ascontiguousarray(train_raw[rows]),query_raw[:,i])
    current[~query_raw_valid]=0.
    return fit.clip(-1,1),current.clip(-1,1),query_raw_valid&old_active[None,:]
