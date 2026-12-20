"""Cross-sectional and individual loadings of the local long-run level."""
import numpy as np


def extend(b,x,stage,info):
    level=np.log(b/.0004)
    cols=[x[:,:,:45],level[...,None],((level.sum(1,keepdims=True)-level)/16)[...,None]]
    ids=np.eye(17)[None,:,:]
    if stage>=2:
        cols.extend(v[...,None]*ids for v in (level,x[:,:,2],x[:,:,3],x[:,:,10]))
    if stage>=3:
        first=x[:,:,7]
        same=np.empty_like(first)
        rest=np.empty_like(first)
        for group in ((0,5,6),(1,8,12),(2,3,11),(4,10,15),(9,13),(7,14,16)):
            excluded=[i for i in range(17) if i not in group]
            for i in group:
                same[:,i]=first[:,[k for k in group if i!=k]].mean(1)
                rest[:,i]=first[:,excluded].mean(1)
        cols.extend(v[...,None]*ids for v in (same,rest,same*(x[:,:,1]-x[:,:,4])))
    if info:
        cols.append(x[:,:,45:47])
    ans=np.concatenate(cols,axis=2)
    assert ans.shape==(*b.shape,[0,47,115,166][stage]+info*2)
    return ans
