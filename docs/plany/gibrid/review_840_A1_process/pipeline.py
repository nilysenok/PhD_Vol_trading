"""Independent artificial issue-before-mask, joint purge, h/version bank checks."""
from unittest.mock import patch
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import a1_quotes840 as P,a1_native840 as N
from models_v2.gl3v.gibrid import a1_bank840 as B,a1_process840 as R,a1_head840 as H


def run():
    ds=np.arange(np.datetime64('2014-01-01'),np.datetime64('2017-01-01'),3)
    frames=[pd.DataFrame(dict(ticker=name,date=pd.to_datetime(ds),rv=(1+.2*np.sin(np.arange(len(ds))/3))*(1+i/10))) for i,name in enumerate(N.NAMES)]
    frame=pd.concat(frames,ignore_index=True);received=[];calls=[];warm_targets={};warm_masks={}
    def fake(records,tag,block_name,warm):
        period=pd.Period(block_name,freq='Q' if 'Q' in block_name else 'Y')
        start,end=np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
        s=ds[(ds>=start)&(ds<=end)]
        if warm:assert sum(str(a['block'])==block_name for _,a in received)==3
        calls.append((block_name,warm));result=[]
        for hi,h in enumerate(N.H):
            row=dict(key=f'{tag}_{block_name}_{h}',s=s.copy(),LJ=np.full((len(s),17),2.+hi),source_sha=str(hi+1)*64)
            if warm:
                where=np.searchsorted(ds,s)+h;target=np.broadcast_to(ds[where,None],(len(s),17)).copy()
                mask=np.ones((len(s),17),bool)
                if len(s)>hi:mask[hi,hi]=False
                row.update(v=target,mask=mask)
                warm_targets[(block_name,h)]=target;warm_masks[(block_name,h)]=mask
            result.append(row)
        return result
    with patch.object(P,'native_block',fake):
        stream=P.replay(frame,'full',2016,{})
        for _ in range(6):received.append(next(stream))
        stream.close()
    assert calls==[('2015Q1',False),('2015Q1',True),('2015Q2',False)]
    for key,old in received[:3]:
        h=int(old['h']);later=dict(received[3:])[key.replace('2015Q1','2015Q2')]
        v=np.stack([warm_targets[('2015Q1',x)] for x in N.H],axis=2)
        expected=old['query_ready'].copy()
        for x in N.H:expected &= warm_masks[('2015Q1',x)]
        expected &= (v[:,:,2]<=old['end']) & ~np.isnat(v).any(axis=2)
        expected &= (old['s'][:,None]<v[:,:,0]) & (v[:,:,0]<v[:,:,1]) & (v[:,:,1]<v[:,:,2])
        d,i=np.where(expected);assert len(d)>0
        np.testing.assert_array_equal(later['train_s'],old['s'][d]);np.testing.assert_array_equal(later['train_i'],i)
        np.testing.assert_array_equal(later['train_x'],old['query_x'][d,i])
        np.testing.assert_array_equal(later['train_LJ'],old['query_LJ'][d,i])
        np.testing.assert_array_equal(later['train_quote_sha'],old['query_quote_sha'][d,i])
        np.testing.assert_array_equal(later['train_v'],v[d,i]);assert (later['train_v'][:,2]<later['cut']).all()
        assert (later['train_key']==key).all() and (later['train_LJ']==2.+N.H.index(h)).all()
    # append must copy issue values; later source mutation cannot rewrite history.
    old=received[0][1];mask=np.zeros_like(old['query_ready']);d,i=np.argwhere(old['query_ready'])[0];mask[d,i]=True
    targets=np.full((*mask.shape,3),np.datetime64('2015-03-01'),dtype='datetime64[D]')
    targets[:,:,1]=np.datetime64('2015-03-02');targets[:,:,2]=np.datetime64('2015-03-03')
    bank=[];B.append(bank,old,mask,targets,'TEST','1'*64);before=bank[0]['LJ'].copy()
    old['query_LJ'][d,i]=99;np.testing.assert_array_equal(bank[0]['LJ'],before)
    assert all(not x.flags.writeable for x in bank[0].values())
    # Fixed17 measure, even with only9 head-active names.
    idx=np.repeat(np.arange(9),22);origins=np.tile(np.arange(22),9);x=np.random.default_rng(4).normal(size=(len(idx),3))
    specs=[H.design(idx,origins,x,r) for r in H.RULES]
    for spec in specs:assert abs(spec['weights'].sum()-22*9/17)<1e-12
    assert all(np.array_equal(z['weights'],specs[0]['weights']) and np.array_equal(z['take'],specs[0]['take']) for z in specs)
    return dict(passed=True,artificial_only=True,issued_before_target_metadata=True,joint_horizon_quality_and_purge=True,
        no_h1_anchor_broadcast=True,as_issued_features_and_LJ_retained=True,immutable_teacher_copy=True,
        fixed17_matched_measures=True,actual_source_or_target_reads=0)


if __name__=='__main__':print(run())
