"""Independent v2 C_ONLY/cold behavior and query-support separation, invented data."""
import numpy as np
from models_v2.gl3v.gibrid import a1_head840 as H,a1_bank840 as B


def run():
    for ranks in ([0,0],[0,1],[1,0]):assert H.policy(9,ranks)=='C_ONLY'
    assert H.policy(9,[1,1])=='FULL' and H.policy(8,[1,1])=='COLD_LJ'
    anchor=np.arange(1,18,dtype=float);idx=np.arange(17);x=np.ones((17,3));ready=np.ones(17,bool)
    ready[0]=False;x[0]=np.nan
    out,eta=H.predict_with_policy('C_ONLY',{'C':(np.zeros(17),np.array([.1,.2]))},anchor,idx,x,ready)
    for i in range(1,4):np.testing.assert_array_equal(out[i],out[0]);np.testing.assert_array_equal(eta[i],eta[0])
    assert (out[:,0]==anchor[0]).all() and (eta[:,0]==0).all()
    cold,_=H.predict_with_policy('COLD_LJ',{},anchor,idx,x,ready)
    np.testing.assert_array_equal(cold,np.broadcast_to(anchor,(4,17)))
    rng=np.random.default_rng(42);i=np.repeat(np.arange(9),22);s=np.tile(np.arange(22),9);train=rng.normal(size=(len(i),3))
    arrays=dict(train_i=i,train_s=s,train_x=train,query_ready=np.ones((22,17),bool),query_x=np.zeros((22,17,3)))
    low=B.potential(arrays);assert str(low['head_policy'])=='FULL' and not low['potential']
    arrays['query_x'][:,:,1:]=1.;high=B.potential(arrays)
    assert str(high['head_policy'])=='FULL' and high['potential']
    arrays['train_x']=train.copy();arrays['train_x'][:,2]=arrays['train_x'][:,1]
    rankfail=B.potential(arrays);assert str(rankfail['head_policy'])=='C_ONLY' and not rankfail['potential']
    return dict(passed=True,all_rank_failures_one_C_ONLY=True,C_H_S_K_bitwise_equal=True,
        cold_and_not_ready_baseline_retained=True,query_support_never_selects_runtime_policy=True,
        rank_failed_block_not_counted_as_potential=True,actual_source_or_target_reads=0)


if __name__=='__main__':print(run())
