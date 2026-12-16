"""Pure input metadata and guard-order audit; no native/source NPZ opened."""
from pathlib import Path
from unittest.mock import patch
import sys,ast
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import screen838 as main
from issue import issue
rng=np.random.default_rng(108382)
counts=np.r_[np.arange(24,33),[0,6,21,0,6,21,0,6]];idx=np.repeat(np.arange(17),counts)
s=np.concatenate([np.arange(n)+3*j for j,n in enumerate(counts)])
z=rng.uniform(-1,1,(len(idx),3));c=np.column_stack([s/100,np.sin(s),np.cos(s)])
q=np.column_stack([np.tanh(s/10),np.tanh(s/20)]);vintage=s//5
zq=rng.uniform(-1,1,(4,17,3));zq[:,9:]=np.nan;zq[0,0]=np.nan
cq=np.ones((4,3))*.1;qq=np.ones((4,2))*.2;source=np.array([1,1,0,1],bool);cq[2]=np.nan;qq[2]=np.nan
legacy=np.ones((4,17),bool);legacy[:,9:]=False;reason=np.zeros((4,17),np.int8);reason[1,2]=4
for common in (np.ones(len(idx),bool),np.arange(len(idx))%4!=0):
    owncounts=np.bincount(idx[common],minlength=17)
    versions=np.array([len(np.unique(vintage[common&(idx==j)])) for j in range(17)])
    levels=np.array([len(np.unique(q[common&(idx==j)],axis=0)) for j in range(17)])
    active=(owncounts>=22)&(versions>=4)&(levels>=3);selected=common&active[idx]
    D=len(np.unique(s[selected]));weight=np.zeros(len(idx))
    for j in np.flatnonzero(active):weight[selected&(idx==j)]=D/(17*owncounts[j])
    actual=main.metadata(idx,s,z,c,q,vintage,common,zq,cq,qq,source,reason,np.ones((4,17)),legacy)
    for key,value in [('active',active),('counts',owncounts),('vintage_counts',versions),('q_counts',levels),('selected',selected),('weights',weight)]:
        np.testing.assert_array_equal(actual[key],value)
    assert actual['D']==D
    params={head:(np.zeros((17,3)),np.zeros(n)) for head,n in [('N',1),('A',4),('V',6)]}
    _,_,masks=issue(zq,cq,qq,np.array([.2,.2]),np.ones((4,17)),active,legacy,reason==0,source,params)
    for a,b in [('common_ready','common_ready'),('private_ready','private_ready'),('eligible','ready'),('common_only','common_only')]:np.testing.assert_array_equal(actual[a],masks[b])
    if selected.any():
        basis=np.column_stack([np.ones(selected.sum()),c[selected]]);weighted=basis*np.sqrt(weight[selected])[:,None]
        coef=np.linalg.lstsq(weighted,q[selected]*np.sqrt(weight[selected])[:,None],rcond=1.e-12)[0]
        residual=q[selected]-np.sum(basis[:,:,None]*coef[None,:,:],axis=1)
        np.testing.assert_allclose(actual['q_residual_max'],abs(residual).max(),atol=1.e-12,rtol=0)
# A failed first gate must occur before np.load or any model helper import in run.
class GateStop(Exception):pass
def stop(*args,**kwargs):raise GateStop
with patch.object(main,'guard',stop),patch.object(main.np,'load',side_effect=AssertionError('NPZ before gate')):
    try:main.run()
    except GateStop:pass
    else:raise AssertionError('missing caller gate')
# Copy whitelist is static; no response or coefficient column appears.
tree=ast.parse(Path(main.__file__).read_text())
assigns={node.targets[0].id:node.value for node in ast.walk(tree) if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)}
keys=ast.literal_eval(assigns['old_keys']);source_keys=ast.literal_eval(assigns['source_keys'])
assert set(keys).isdisjoint({'train_r','train_Y','Y','rho','beta','forecasts'})
assert set(source_keys).isdisjoint({'rv','Y','rho','beta','forecasts'})
print('PASS independent metadata A/unionD/fixed17/weightedrank/masks; guard before NPZ; response-free whitelist')
