"""Independent R1 common/private mask and query application; no data reader."""
import numpy as np
RULES=('N','A','V','K')

def issue(z,c,q,q0,parent,active,old_valid,path_valid,known,parameters):
    z=np.asarray(z,float);active=np.asarray(active,bool);parent=np.asarray(parent,float)
    common=np.asarray(path_valid,bool)&np.asarray(known,bool)[:,None]&np.isfinite(parent)&(parent>0)
    private=common&np.asarray(old_valid,bool)&np.isfinite(z).all(2)&active[None,:]
    common_only=common&~active[None,:]
    ready=private|common_only
    if active.sum()<9:ready[:]=False
    common_only=ready&~active[None,:]
    out=np.broadcast_to(parent,(4,*parent.shape)).copy();raw=np.full(out.shape,np.nan)
    if active.sum()<9:return out,raw,dict(common_ready=common,private_ready=private,common_only=common_only,ready=ready)
    assert np.isfinite(c[np.asarray(known,bool)]).all() and np.isfinite(q[np.asarray(known,bool)]).all()
    for k,name in enumerate(RULES):
        head='V' if name=='K' else name;beta,gamma=parameters[head]
        assert np.all(beta[~active]==0)
        days,stocks=np.where(ready);shared=np.full(len(days),gamma[0])
        if head!='N':shared+=np.sum(c[days]*gamma[1:4],axis=1)
        if head=='V':shared+=np.sum((np.broadcast_to(q0,(len(days),2)) if name=='K' else q[days])*gamma[4:6],axis=1)
        personal=np.zeros(len(days));use=active[stocks]
        personal[use]=np.sum(z[days[use],stocks[use]]*beta[stocks[use]],axis=1)
        raw[k,days,stocks]=shared+personal
        out[k,days,stocks]=parent[days,stocks]*np.exp(np.clip(shared+personal,-.5,.5))
    return out,raw,dict(common_ready=common,private_ready=private,common_only=common_only,ready=ready)
